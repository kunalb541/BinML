"""Unit, causality, physics, Breaker #10 regression & ONNX parity tests for `BinML-LSST v2` (ELAsTiCC v2 20-class stack)."""
from __future__ import annotations

import numpy as np
import pytest
import torch

from pipeline.lsst.classes_lsst_v2 import (
    BROAD_NAMES_V2,
    CLASS_NAMES_LSST_V2,
    ELASTICC2_DIR_TO_IDX,
    ELASTICC2_GENTYPE_TO_IDX,
    ELASTICC2_OFFICIAL19_NAMES,
    N_CLASSES_LSST_V2,
    merge_probs_20_to_broad5,
    merge_probs_20_to_official19,
    merge_probs_20_to_top2,
)
from pipeline.lsst.features_lsst import encode_lsst_metadata
from pipeline.lsst.features_lsst_v2 import (
    META_DIM_LSST_V2,
    _ra_dec_to_galactic_deg,
    encode_lsst_metadata_v2,
    from_fink_lsst_api_v2,
    map_plasticc_v1_meta8_to_v2_meta15,
    tokenize_lsst_v2_lightcurve,
    tokenize_zenodo_lsst_microlensing_row_v2,
)
from pipeline.lsst.model_lsst import _recompute_causal_scale_and_band_stats_gpu
from pipeline.lsst.model_lsst_v2 import (
    apply_lsst_v2_train_augmentations,
    build_binml_lsst_v2,
    hierarchical_elasticc2_loss,
)


def test_lsst_v2_taxonomy_completeness_and_exact_marginalization():
    assert N_CLASSES_LSST_V2 == 20
    assert len(ELASTICC2_OFFICIAL19_NAMES) == 19
    assert len(ELASTICC2_DIR_TO_IDX) == 32
    assert set(ELASTICC2_GENTYPE_TO_IDX.values()) == set(range(N_CLASSES_LSST_V2))
    assert set(ELASTICC2_DIR_TO_IDX.values()) == set(range(N_CLASSES_LSST_V2))

    rng = np.random.default_rng(7)
    raw = rng.uniform(0.01, 1.0, size=(12, N_CLASSES_LSST_V2))
    probs = raw / raw.sum(axis=1, keepdims=True)
    p19 = merge_probs_20_to_official19(probs)
    p5 = merge_probs_20_to_broad5(probs)
    p2 = merge_probs_20_to_top2(probs)
    np.testing.assert_allclose(p19.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(p5.sum(axis=1), 1.0, atol=1e-12)
    np.testing.assert_allclose(p2.sum(axis=1), 1.0, atol=1e-12)
    # uLens-Single (8) + uLens-Binary (9) == official19 uLens (8)
    np.testing.assert_allclose(probs[:, 8] + probs[:, 9], p19[:, 8], atol=1e-12)


def test_lsst_v2_metadata_15d_echo_guard_and_host_offset_separation():
    assert META_DIM_LSST_V2 == 15

    # Exact Galactic coordinates check: Galactic Center & North Galactic Pole
    gl_gc, gb_gc = _ra_dec_to_galactic_deg(266.405, -28.936)
    assert abs(gb_gc) < 0.15 and (gl_gc < 0.2 or gl_gc > 359.8)
    _, gb_ngp = _ra_dec_to_galactic_deg(192.85948, 27.12825)
    assert abs(gb_ngp - 90.0) < 0.05

    # ELAsTiCC2 SNANA quirk: HOSTGAL_PHOTOZ_ERR ~= HOSTGAL_PHOTOZ (0.62), but Q080-Q020 gives true sigma ~0.132!
    mv = encode_lsst_metadata_v2(
        hostgal_photoz=0.625,
        hostgal_photoz_err=0.621,
        hostgal_zphot_q020=0.503,
        hostgal_zphot_q080=0.725,
        mwebv=0.05,
        ra_deg=150.0,
        dec_deg=2.0,
        hostgal_nmatch=1,
        hostgal_snsep=0.05,
        hostgal_ddlr=0.08,
        hostgal_mag_g=24.2,
        hostgal_mag_r=22.8,
    )
    assert mv.shape == (META_DIM_LSST_V2,) and np.all(np.isfinite(mv))
    assert mv[0] == 1.0
    assert abs(float(mv[2]) - (0.725 - 0.503) / 1.683242467) < 1e-4  # true quantile sigma, NOT 0.621!
    assert mv[3] == 1.0          # has_mwebv
    assert mv[8] == 1.0          # has_host
    assert mv[9] == 1.0          # has_host_offset
    assert mv[10] > 0.0 and mv[11] > 0.0
    assert mv[12] == 1.0         # has_host_mag
    assert abs(float(mv[13]) - (22.8 - 22.0) / 4.0) < 1e-4
    assert abs(float(mv[14]) - (24.2 - 22.8) / 2.0) < 1e-4

    # Echo guard when Q020/Q080 quantiles are absent: HOSTGAL_PHOTOZ_ERR == HOSTGAL_PHOTOZ falls back to 0.08!
    mv_echo = encode_lsst_metadata_v2(hostgal_photoz=0.625, hostgal_photoz_err=0.621)
    assert abs(float(mv_echo[2]) - 0.08) < 1e-6
    assert mv_echo[8] == 1.0 and mv_echo[9] == 0.0  # has_host=1, has_host_offset=0 (never nuclear AGN!)

    # Hostless Galactic star (ELAsTiCC2 sentinels -9 & 999): zero fake z=0.0 shortcut!
    mv_gal = encode_lsst_metadata_v2(
        hostgal_photoz=-9.0, hostgal_photoz_err=-9.0, hostgal_snsep=-9.0,
        hostgal_ddlr=-9.0, hostgal_mag_g=999.0, hostgal_mag_r=999.0,
        hostgal_nmatch=0, mwebv=0.12, ra_deg=266.4, dec_deg=-28.9,
    )
    assert mv_gal[0] == 0.0 and mv_gal[8] == 0.0 and mv_gal[9] == 0.0 and mv_gal[12] == 0.0
    assert mv_gal[3] == 1.0 and mv_gal[5] < 0.01  # Galactic plane |b|/90 ~ 0!


def test_lsst_v2_live_fink_adapter_breaker10_regressions():
    # 1. MilliQuas QSO with pstar=0.99 (must NOT be misclassified as Galactic star!) + 'Fail' on newest row + artifacts!
    tok_qso = from_fink_lsst_api_v2(
        [
            # Newer row has literal 'Fail' strings and glint_trail artifact!
            {"r:midpointMjdTai": 61384.0, "r:band": "i", "r:psfFlux": 99999.0, "r:psfFluxErr": 100.0,
             "r:ra": 150.11, "r:dec": 3.0, "r:glint_trail": True, "f:xm_milliquas_redshift": "Fail"},
            {"r:midpointMjdTai": 61383.0, "r:band": "r", "r:psfFlux": 88888.0, "r:psfFluxErr": 100.0,
             "r:ra": 150.11, "r:dec": 3.0, "r:pixelFlags_offimage": True},
            {"r:midpointMjdTai": 61382.0, "r:band": "r", "r:psfFlux": 9500.0, "r:psfFluxErr": 220.0,
             "r:ra": 150.11, "r:dec": 3.0, "f:xm_milliquas_redshift": "Fail", "f:xm_legacydr8_pstar": 0.99},
            {"r:midpointMjdTai": 61380.0, "r:band": "g", "r:psfFlux": 8000.0, "r:psfFluxErr": 200.0,
             "r:ra": 150.11, "r:dec": 3.0, "f:xm_milliquas_redshift": 0.34, "f:xm_milliquas_type": "Q", "r:reliability": 0.99},
        ],
        include_metadata=True,
    )
    assert tok_qso["n_valid"] == 2  # 2 artifact epochs cleanly filtered out!
    assert tok_qso["live_meta"]["n_filtered_artifacts"] == 2 and tok_qso["live_meta"]["glint_trail"] is True
    assert tok_qso["live_meta"]["is_confirmed_star"] is False
    assert tok_qso["meta"][0] == 1.0  # has_photoz recovered past 'Fail' on newer row!
    assert tok_qso["meta"][3] == 0.0  # has_mwebv = 0 cleanly on live Fink
    assert tok_qso["meta"][8] == 1.0 and tok_qso["meta"][9] == 1.0  # nuclear QSO offset set
    assert tok_qso["live_meta"]["milliquas_type"] == "Q" and tok_qso["live_meta"]["reliability"] == 0.99

    # 2. Live Fink SN with Legacy DR8 photo-z, Mangrove cosmological D_A (Mpc), AND NaN/"False"/"Fail" flags!
    tok_sn = from_fink_lsst_api_v2(
        [
            {"r:midpointMjdTai": 61380.0, "r:band": "r", "r:psfFlux": 5000.0, "r:psfFluxErr": 150.0,
             "r:ra": 180.0, "r:dec": 20.0, "r:glint_trail": float("nan"), "r:pixelFlags_offimage": "False",
             "f:xm_legacydr8_zphot": 0.12, "f:xm_legacydr8_e_zphot": 0.03,
             "f:xm_mangrove_ang_dist": 412.5, "f:xm_mangrove_lum_dist": 520.0},
            {"r:midpointMjdTai": 61382.0, "r:band": "g", "r:psfFlux": 4200.0, "r:psfFluxErr": 140.0,
             "r:ra": 180.0, "r:dec": 20.0, "r:glint_trail": "0", "r:pixelFlags_offimage": "Fail"},
        ],
        include_metadata=True,
    )
    assert tok_sn["n_valid"] == 2 and tok_sn["live_meta"]["n_filtered_artifacts"] == 0
    assert tok_sn["live_meta"]["glint_trail"] is False
    assert tok_sn["meta"][0] == 1.0   # has_photoz=1
    assert tok_sn["meta"][8] == 1.0   # has_host=1
    assert tok_sn["meta"][9] == 0.0   # has_host_offset=0 (never collides with nuclear AGN, never misuses D_A Mpc!)
    assert tok_sn["meta"][10] == 0.0 and tok_sn["meta"][11] == 0.0
    assert tok_sn["live_meta"]["mangrove_lum_dist_mpc"] == 520.0


def test_lsst_v2_plasticc_meta8_to_meta15_and_zenodo_v2_tokenizer():
    # Row 0: extragalactic in Southern Galactic Hemisphere (b < 0); Row 1: PLAsTiCC Galactic star (z=0.0!)
    m8_exg = encode_lsst_metadata(hostgal_photoz=0.45, hostgal_photoz_err=0.05, mwebv=0.10, ddf_bool=0, ra_deg=30.0, dec_deg=-60.0)
    m8_gal = encode_lsst_metadata(hostgal_photoz=0.0, hostgal_photoz_err=0.0, mwebv=0.30, ddf_bool=0, ra_deg=266.4, dec_deg=-28.9)
    m15 = map_plasticc_v1_meta8_to_v2_meta15(np.stack([m8_exg, m8_gal], axis=0))
    assert m15.shape == (2, META_DIM_LSST_V2) and np.all(np.isfinite(m15))
    # Extragalactic row: exact log1p(0.45), sig_z=0.05, log1p(0.10)/2, positive |b|/90, has_host=1, has_host_offset=0
    assert m15[0, 0] == 1.0 and abs(float(m15[0, 1]) - np.log1p(0.45)) < 1e-5
    assert abs(float(m15[0, 2]) - 0.05) < 1e-5
    assert m15[0, 3] == 1.0 and abs(float(m15[0, 4]) - np.log1p(0.10) / 2.0) < 1e-5
    assert 0.5 < float(m15[0, 5]) < 1.0  # |b|/90 strictly positive even for b < 0!
    assert m15[0, 8] == 1.0 and m15[0, 9] == 0.0 and m15[0, 12] == 0.0
    # Galactic star row: ZERO fake z=0 shortcut (`has_photoz=0, has_host=0`)!
    assert m15[1, 0] == 0.0 and m15[1, 1] == 0.0 and m15[1, 8] == 0.0
    assert m15[1, 3] == 1.0 and abs(float(m15[1, 4]) - np.log1p(0.30) / 2.0) < 1e-5
    assert float(m15[1, 5]) < 0.01

    # Zenodo-ML single-band v2 tokenizer: strictly causal with 15-D meta
    t_z = np.linspace(60000.0, 60300.0, 80)
    m_z = np.full(80, 20.5)
    m_z[25:35] = 19.2  # early peak
    m_z_fut = m_z.copy()
    m_z_fut[65:75] = 15.0  # huge future caustic spike beyond +15d
    me_z = np.full(80, 0.02)
    tok_a = tokenize_zenodo_lsst_microlensing_row_v2(t_z, m_z, me_z, band_name="r", ra_deg=267.8, dec_deg=-29.2, horizon_days=15.0)
    tok_b = tokenize_zenodo_lsst_microlensing_row_v2(t_z, m_z_fut, me_z, band_name="r", ra_deg=267.8, dec_deg=-29.2, horizon_days=15.0)
    assert tok_a["meta"].shape == (META_DIM_LSST_V2,) and tok_a["n_valid"] > 0
    np.testing.assert_allclose(tok_a["obs_feats"], tok_b["obs_feats"], atol=1e-6)
    np.testing.assert_allclose(tok_a["band_stats"], tok_b["band_stats"], atol=1e-6)


def test_lsst_v2_hierarchical_loss_strictly_proper_and_augmentations_breaker10(tmp_path):
    # 1. Verify hierarchical_elasticc2_loss(label_smoothing=0.0) is a strictly proper scoring rule!
    rng = np.random.default_rng(42)
    p_true = rng.dirichlet(np.ones(N_CLASSES_LSST_V2))
    z_opt = torch.log(torch.tensor(p_true, dtype=torch.float64)).unsqueeze(0).expand(N_CLASSES_LSST_V2, -1)
    y_all = torch.arange(N_CLASSES_LSST_V2, dtype=torch.long)

    def _expected_loss(z_row: torch.Tensor) -> float:
        total = 0.0
        for c in range(N_CLASSES_LSST_V2):
            lc = hierarchical_elasticc2_loss(z_row.unsqueeze(0), torch.tensor([c]), label_smoothing=0.0)
            total += float(p_true[c]) * float(lc.item())
        return total

    l_opt = _expected_loss(z_opt[0])
    for trial in range(5):
        z_pert = z_opt[0] + torch.tensor(rng.normal(0.0, 0.4, size=N_CLASSES_LSST_V2))
        assert _expected_loss(z_pert) > l_opt + 1e-6

    # 2. Strict causal isolation under GPU post-trigger horizon truncation + Year-1 pre-crop + band drop
    t = np.linspace(60000.0, 60400.0, 120)
    b = (np.arange(120) % 6).astype(np.int8)
    f = np.zeros(120, dtype=np.float64)
    f[40:55] = 40.0     # first detection at idx 40 -> 40 pre-trigger points!
    f[95:115] = 8000.0  # massive future flare well past +20d!
    fe = np.full(120, 2.0)
    det = np.abs(f) >= 5.0 * fe
    mv = encode_lsst_metadata_v2(
        hostgal_photoz=0.25, mwebv=0.04, ra_deg=120.0, dec_deg=-20.0,
        hostgal_nmatch=1, hostgal_snsep=0.4, hostgal_mag_r=21.5, hostgal_mag_g=22.2,
    )

    tok_full = tokenize_lsst_v2_lightcurve(t, b, f, fe, det, meta_vec=mv)
    f_clean = f.copy()
    f_clean[95:115] = 0.0
    tok_clean = tokenize_lsst_v2_lightcurve(t, b, f_clean, fe, det, meta_vec=mv)

    g1 = torch.Generator().manual_seed(77)
    g2 = torch.Generator().manual_seed(77)
    aug_kw = dict(
        causal_prefix_prob=1.0, min_horizon_days=20.0, max_horizon_days=20.01,
        pre_crop_prob=1.0, band_subset_drop_prob=1.0, obs_drop_prob=0.0,
        photoz_drop_prob=0.0, mwebv_drop_prob=0.0, gal_l_drop_prob=0.0,
        host_offset_drop_prob=0.0, host_mag_drop_prob=0.0, full_host_drop_prob=0.0,
        all_meta_drop_prob=0.0, time_jitter_days=0.0,
    )
    aug1 = apply_lsst_v2_train_augmentations(
        torch.from_numpy(tok_full["obs_feats"][None]), torch.from_numpy(tok_full["times"][None]),
        torch.from_numpy(tok_full["bands"][None]).long(), torch.from_numpy(tok_full["valid"][None]),
        torch.from_numpy(tok_full["meta"][None]), torch.from_numpy(tok_full["band_stats"][None]),
        generator=g1, **aug_kw,
    )
    aug2 = apply_lsst_v2_train_augmentations(
        torch.from_numpy(tok_clean["obs_feats"][None]), torch.from_numpy(tok_clean["times"][None]),
        torch.from_numpy(tok_clean["bands"][None]).long(), torch.from_numpy(tok_clean["valid"][None]),
        torch.from_numpy(tok_clean["meta"][None]), torch.from_numpy(tok_clean["band_stats"][None]),
        generator=g2, **aug_kw,
    )
    np.testing.assert_allclose(aug1[0].numpy(), aug2[0].numpy(), atol=1e-4)
    np.testing.assert_allclose(aug1[5].numpy(), aug2[5].numpy(), atol=1e-4)
    assert int(aug1[3].sum()) >= 1 and int(aug1[3].sum()) < int(tok_full["valid"].sum())

    # 3. Bounded uniform jitter AFTER causal recomputation preserves dt/slope on 15-min Rubin paired visits!
    t_pair = np.array([60000.0, 60000.01, 60002.0, 60002.01], dtype=np.float64)
    tok_p = tokenize_lsst_v2_lightcurve(
        t_pair, ["r", "r", "r", "r"], np.array([10.0, 50.0, 80.0, 82.0]), np.full(4, 2.0),
        np.array([True, True, True, True]), meta_vec=mv,
    )
    g_j = torch.Generator().manual_seed(123)
    obs_j, tms_j, _, vld_j, _, _ = apply_lsst_v2_train_augmentations(
        torch.from_numpy(tok_p["obs_feats"][None]), torch.from_numpy(tok_p["times"][None]),
        torch.from_numpy(tok_p["bands"][None]).long(), torch.from_numpy(tok_p["valid"][None]),
        torch.from_numpy(tok_p["meta"][None]), torch.from_numpy(tok_p["band_stats"][None]),
        causal_prefix_prob=0.0, pre_crop_prob=0.0, band_subset_drop_prob=0.0, obs_drop_prob=0.0,
        photoz_drop_prob=0.0, mwebv_drop_prob=0.0, gal_l_drop_prob=0.0, host_offset_drop_prob=0.0,
        host_mag_drop_prob=0.0, full_host_drop_prob=0.0, all_meta_drop_prob=0.0,
        time_jitter_days=0.015, generator=g_j,
    )
    # Jitter bounded strictly in [-0.015, +0.015], AND ch5/ch6/ch7 untouched from exact causal values!
    diff_t = (tms_j[0, :4] - torch.from_numpy(tok_p["times"][:4])).abs().max().item()
    assert diff_t <= 0.015 + 1e-6
    np.testing.assert_allclose(obs_j[0, :4, 5:8].numpy(), tok_p["obs_feats"][:4, 5:8], atol=1e-6)

    # 4. Empty valid mask (`n_vis == 0`) inside causal recompute & model forward yields strictly finite outputs (zero NaN!)
    empty_vld = torch.zeros_like(torch.from_numpy(tok_p["valid"][None]))
    obs_e, bs_e = _recompute_causal_scale_and_band_stats_gpu(
        torch.from_numpy(tok_p["obs_feats"][None]), torch.from_numpy(tok_p["times"][None]),
        torch.from_numpy(tok_p["bands"][None]).long(), empty_vld, torch.tensor([True]),
    )
    assert torch.isfinite(obs_e).all() and bs_e is not None and torch.isfinite(bs_e).all() and (bs_e == 0.0).all()

    # 5. Forward + Hierarchical ELAsTiCC v2 Loss + Backward pass on full default v2 architecture
    model = build_binml_lsst_v2()
    assert 1_000_000 < model.count_parameters() < 2_500_000
    obs_b = torch.from_numpy(np.stack([tok_full["obs_feats"], tok_clean["obs_feats"]]))
    tms_b = torch.from_numpy(np.stack([tok_full["times"], tok_clean["times"]]))
    bds_b = torch.from_numpy(np.stack([tok_full["bands"], tok_clean["bands"]])).long()
    vld_b = torch.from_numpy(np.stack([tok_full["valid"], tok_clean["valid"]]))
    mt_b = torch.from_numpy(np.stack([tok_full["meta"], tok_clean["meta"]]))
    bs_b = torch.from_numpy(np.stack([tok_full["band_stats"], tok_clean["band_stats"]]))
    y_b = torch.tensor([0, 9], dtype=torch.long)  # SNIa & uLens-Binary

    lg, em = model(obs_b, tms_b, bds_b, vld_b, mt_b, bs_b, return_embed=True)
    assert lg.shape == (2, N_CLASSES_LSST_V2) and em.shape == (2, 128)
    loss = hierarchical_elasticc2_loss(lg, y_b)
    assert torch.isfinite(loss)
    loss.backward()
    assert any(p.grad is not None and torch.isfinite(p.grad).all() for p in model.parameters())

    # 6. Opset-17 ONNX export & parity check on 20-class 15-D meta v2 model (verifying non-mutating copy!)
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    from pipeline.lsst.onnx_export import export_lsst_model_to_onnx

    model.train()  # Verify export_lsst_model_to_onnx does NOT mutate caller's mode!
    ox_path = tmp_path / "lsst_v2_test.onnx"
    info = export_lsst_model_to_onnx(model, ox_path, opset=17, verify=True)
    assert model.training is True  # Non-mutating deep-copy verified!
    assert info["max_logit_diff"] < 1e-3 and info["max_embed_diff"] < 1e-3
    assert info["size_mb"] < 8.0


def test_lsst_v2_onnx_scorer_and_cohosted_fastapi_endpoints(tmp_path):
    """End-to-end zero-PyTorch ONNX scorer + co-hosted FastAPI v2 routes + prospective TNS accuracy."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("fastapi")
    import json
    from fastapi.testclient import TestClient
    from broker.api import create_app
    from broker.config import BrokerConfig
    from broker.engine import BrokerEngine
    from broker.lsst_scorer import OnnxLSSTEnsembleScorer
    from pipeline.lsst.onnx_export import export_lsst_model_to_onnx

    # 1. Export a tiny 2-member synthetic v2 ONNX bundle (`20` classes, `15`-D meta)
    bdir = tmp_path / "lsst_v2_onnx"
    bdir.mkdir(parents=True, exist_ok=True)
    members_meta = []
    unif = [1.0 / N_CLASSES_LSST_V2] * N_CLASSES_LSST_V2
    for s in (1, 2):
        torch.manual_seed(100 + s)
        m = build_binml_lsst_v2(d_model=32, n_heads=4, n_layers=1, embed_dim=16).eval()
        exp = export_lsst_model_to_onnx(m, bdir / f"lsst_v2_s{s}.onnx", opset=17, verify=True)
        members_meta.append({
            "seed": s,
            "onnx_file": f"lsst_v2_s{s}.onnx",
            "size_mb": exp["size_mb"],
            "calibration": {
                "temperature": 1.0,
                "prior_bias": [0.0] * N_CLASSES_LSST_V2,
                "nll_before": 1.0, "nll_after": 1.0, "ece_before": 0.01, "ece_after": 0.01,
                "normalize_logits": True,
            },
            "train_effective_prior": unif,
            "mahalanobis": {
                "class_means": np.zeros((N_CLASSES_LSST_V2, 16)).tolist(),
                "precision": np.eye(16).tolist(),
                "threshold_95": 10.0,
                "threshold_99": 20.0,
            },
        })
    bundle = {
        "bundle_version": "binml-lsst-v2-elasticc2-onnx",
        "taxonomy": "elasticc2-20class",
        "meta_dim": META_DIM_LSST_V2,
        "class_names": list(CLASS_NAMES_LSST_V2),
        "n_members": 2,
        "members": members_meta,
        "ens_calibration": {
            "temperature": 1.0, "prior_bias": [0.0] * N_CLASSES_LSST_V2,
            "nll_before": 1.0, "nll_after": 1.0, "ece_before": 0.01, "ece_after": 0.01,
            "normalize_logits": False,
        },
        "balanced_prior": unif,
        "sky_prior": unif,
        "ens_maha_thresholds": [1.0, 2.0],
        "conformal_q95_balanced": [0.99] * N_CLASSES_LSST_V2,
        "conformal_q95_sky": [0.99] * N_CLASSES_LSST_V2,
        "benchmark_summary": {"elasticc2_20class_sky_acc": 0.91, "elasticc2_5broad_acc": 0.97},
    }
    (bdir / "lsst_v2_ens3_bundle.json").write_text(json.dumps(bundle))

    # 2. Scorer directly auto-detects v2 (`20` classes, `15`-D meta, 5-way ELAsTiCC hierarchy + top2)
    sc = OnnxLSSTEnsembleScorer(bdir)
    assert sc.is_v2 is True and sc.n_classes == 20 and sc.meta_dim == 15
    tok = from_fink_lsst_api_v2(
        [{"r:midpointMjdTai": 61380.0, "r:band": "r", "r:psfFlux": 5000.0, "r:psfFluxErr": 120.0, "r:ra": 180.0, "r:dec": 10.0}],
        include_metadata=True,
    )
    out = sc.score_one(tok)
    assert out["taxonomy"] == "elasticc2-20class"
    assert len(out["probabilities"]) == 20
    assert set(out["superclass_probabilities"].keys()) == set(BROAD_NAMES_V2)
    assert set(out["top2_probabilities"].keys()) == {"Non-Recurring", "Recurring"}

    # 3. Co-hosted FastAPI app mounts v2 bundle cleanly across all LSST endpoints!
    cfg = BrokerConfig(
        db_path=tmp_path / "roman.db",
        lsst_db_path=tmp_path / "lsst.db",
        lsst_onnx_dir=bdir,
        lsst_auto_poll_minutes=0,
    )
    app = create_app(BrokerEngine(cfg))
    with TestClient(app) as client:
        st = client.get("/api/v1/lsst/status").json()
        assert st["online"] is True and st["model"]["is_v2"] is True and len(st["classes"]) == 20
        assert "prospective_tns" in st

        # Upload CSV with 15-D optional host metadata
        r_up = client.post("/api/v1/lsst/classify/upload", json={
            "text": "mjd,band,flux,flux_err\n61380.0,g,120.0,5.0\n61382.0,r,180.0,6.0\n",
            "ra_deg": 180.0, "dec_deg": 10.0, "hostgal_photoz": 0.15, "hostgal_snsep": 1.2, "hostgal_mag_r": 21.0,
        })
        assert r_up.status_code == 200 and len(r_up.json()["probabilities"]) == 20

        # Raw DIA packet (8-D adapter auto-upgraded to 15-D seamlessly!)
        r_dia = client.post("/api/v1/lsst/classify/dia", json={
            "packet": {
                "diaSources": [{"midpointMjdTai": 61380.0, "band": "r", "psfFlux": 8000.0, "psfFluxErr": 200.0}],
                "diaObject": {"ra": 180.0, "decl": 10.0, "hostgal_photoz": 0.2},
            }
        })
        assert r_dia.status_code == 200 and len(r_dia.json()["probabilities"]) == 20

        # Fink API endpoint (uses from_fink_lsst_api_v2!)
        r_fink = client.post("/api/v1/lsst/classify/fink-api", json={
            "sources": [{"r:midpointMjdTai": 61380.0, "r:band": "r", "r:psfFlux": 8000.0, "r:psfFluxErr": 200.0, "r:ra": 150.0, "r:dec": 3.0, "f:xm_milliquas_redshift": 0.34}],
        })
        assert r_fink.status_code == 200 and r_fink.json()["score"]["taxonomy"] == "elasticc2-20class"

        # Balanced prior query parameter works seamlessly!
        r_al = client.get("/api/v1/lsst/alerts?prior_mode=balanced")
        assert r_al.status_code == 200 and r_al.json()["prior_mode"] == "balanced"

        # Universal survey-agnostic alert endpoints: ANY Roman (non-GBTDS HLTDS/HLWAS) OR LSST alert!
        r_hltds = client.post("/api/v1/classify/alert", json={
            "packet": {
                "objectId": "ROMAN_HLTDS_SN_001",
                "field": "HLTDS-DEEP",
                "ra": 53.12, "dec": -27.81,
                "photometry": [
                    {"mjd": 62100.0, "filter": "R062", "psfFlux": 1500.0, "psfFluxErr": 40.0},
                    {"mjd": 62105.0, "filter": "J129", "psfFlux": 3200.0, "psfFluxErr": 55.0},
                    {"mjd": 62110.0, "filter": "H158", "psfFlux": 4100.0, "psfFluxErr": 60.0},
                ],
            }
        })
        assert r_hltds.status_code == 200
        jh = r_hltds.json()
        assert jh["survey"] == "roman" and jh["field"] == "HLTDS-DEEP" and jh["n_obs"] == 3 and jh["label"] in jh["probabilities"]

        # Non-GBTDS Roman HLWAS alert with ONLY F213 (no F146!) & only 2 epochs -> promoted cleanly!
        r_hlwas = client.post("/api/v1/classify/roman", json={
            "packet": {
                "objectId": "ROMAN_HLWAS_002",
                "field": "HLWAS",
                "ra": 150.0, "dec": 2.1,
                "photometry": [
                    {"mjd": 62500.0, "filter": "K213", "mag": 21.4, "mag_err": 0.03},
                    {"mjd": 62504.0, "filter": "F213", "mag": 20.1, "mag_err": 0.02},
                ],
            }
        })
        assert r_hlwas.status_code == 200 and r_hlwas.json()["survey"] == "roman" and r_hlwas.json()["n_obs"] == 2

        # Rubin/LSST Commissioning single-epoch alert auto-routed cleanly via universal endpoint!
        r_uni_lsst = client.post("/api/v1/classify/alert", json={
            "packet": {
                "sources": [{"r:diaObjectId": "171194008855904310", "r:midpointMjdTai": 61380.0, "r:band": "g", "r:psfFlux": 5500.0, "r:psfFluxErr": 140.0, "r:ra": 180.0, "r:dec": 10.0}],
            }
        })
        assert r_uni_lsst.status_code == 200 and r_uni_lsst.json()["survey"] == "lsst"
        assert len(r_uni_lsst.json()["score"]["probabilities"]) == 20

    # 4. NOIRLab ANTARES v2 Rubin tokenizer extracts exact signed DIA flux + full 15-D host/offset/E(B-V) metadata!
    from broker.ingest.antares_lsst import tokenize_antares_v2_lsst_locus

    tok_ant = tokenize_antares_v2_lsst_locus(
        {"locus_id": "ANT2026test01", "ra": 150.332, "dec": 1.312, "tags": ["young_rubin_transients", "in_LSSTDDF"]},
        [
            {"properties": {"ant_survey": 4, "lsst_diaSource_diaObjectId": 171317162587717784,
                            "lsst_diaSource_midpointMjdTai": 61380.3, "lsst_diaSource_band": "r",
                            "lsst_diaSource_psfFlux": 1200.0, "lsst_diaSource_psfFluxErr": 90.0,
                            "lsst_diaSource_glint_trail": False}},
            {"properties": {"ant_survey": 4, "lsst_diaSource_midpointMjdTai": 61381.0, "lsst_diaSource_band": "g",
                            "lsst_diaSource_psfFlux": 9999.0, "lsst_diaSource_psfFluxErr": 50.0,
                            "lsst_diaSource_glint_trail": True}},  # filtered artifact!
            {"properties": {"ant_survey": 2, "ant_mjd": 59000.0, "ant_passband": "g"}},  # non-LSST ZTF row ignored!
        ],
        [
            {"catalog_name": "sdss_gals", "ra": 150.3317, "dec": 1.3119,
             "properties": {"z": 0.192, "zErr": 0.04, "petroMag_g": 22.8, "petroMag_r": 22.1, "extinction_r": 0.08}},
        ],
        use_v2_meta=True,
    )
    assert tok_ant["n_valid"] == 1 and tok_ant["live_meta"]["n_filtered_artifacts"] == 1
    assert tok_ant["live_meta"]["dia_object_id"] == "171317162587717784"
    mv_a = tok_ant["meta"]
    assert mv_a[0] == 1.0 and mv_a[3] == 1.0 and mv_a[8] == 1.0 and mv_a[9] == 1.0 and mv_a[12] == 1.0
    assert sc.score_one(tok_ant)["taxonomy"] == "elasticc2-20class"


def test_lsst_v2_security_antares_merge_and_universal_regressions(tmp_path):
    """Regressions for path-traversal guards, atomic ANTARES host matching, TNS prefix, DB merge, and rate-limiting."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("fastapi")
    import json
    from fastapi.testclient import TestClient
    from broker.api import create_app
    from broker.config import BrokerConfig
    from broker.engine import BrokerEngine
    from broker.ingest.antares_lsst import fetch_antares_locus_bundle, tokenize_antares_v2_lsst_locus
    from broker.lsst_db import LSSTAlertStore
    from pipeline.lsst.onnx_export import export_lsst_model_to_onnx

    # 1. Direct ANTARES bundle helper rejects path traversal!
    for bad_id in ("..", "../alerts", ".hidden", "ANT..foo"):
        with pytest.raises(ValueError):
            fetch_antares_locus_bundle(bad_id)

    # 2. ANTARES v2 TNS prefix formatting + atomic closest-host selection (zero cross-galaxy field mixing!)
    tok_host = tokenize_antares_v2_lsst_locus(
        {"locus_id": "ANT2026host01", "ra": 150.0, "dec": 1.0},
        [
            {"properties": {"ant_survey": 4, "lsst_diaSource_diaObjectId": 999001,
                            "lsst_diaSource_midpointMjdTai": 61390.0, "lsst_diaSource_band": "r",
                            "lsst_diaSource_psfFlux": 2200.0, "lsst_diaSource_psfFluxErr": 80.0}},
        ],
        [
            {"catalog_name": "tns_public_objects", "ra": 150.0, "dec": 1.0,
             "properties": {"name_prefix": "AT", "name": "2026juz", "type": "SN Ia"}},
            # Farther galaxy (5" away) WITH photo-z=0.55
            {"catalog_name": "sdss_gals", "ra": 150.0, "dec": 1.0 + 5.0 / 3600.0,
             "properties": {"z": 0.55, "zErr": 0.03, "petroMag_r": 21.0, "extinction_r": 0.0914}},
            # Closer galaxy (1" away) WITHOUT photo-z -> must NOT inherit z=0.55 from the 5" galaxy!
            {"catalog_name": "sdss_gals", "ra": 150.0, "dec": 1.0 + 1.0 / 3600.0,
             "properties": {"petroMag_g": 23.0, "petroMag_r": 22.0}},
            # Unrelated galaxy 60" away -> excluded from host_nmatch!
            {"catalog_name": "sdss_gals", "ra": 150.0, "dec": 1.0 + 60.0 / 3600.0,
             "properties": {"z": 0.99}},
        ],
        use_v2_meta=True,
    )
    assert tok_host["live_meta"]["tns_name"] == "AT 2026juz"
    assert tok_host["live_meta"]["tns_type"] == "SN Ia"
    assert tok_host["live_meta"]["hostgal_photoz"] is None  # did NOT mix z=0.55 from the farther galaxy!
    assert tok_host["meta"][0] == 0.0   # has_photoz=0 (closest host lacks z)
    assert tok_host["meta"][3] == 1.0   # foreground Milky Way E(B-V) still populated!
    assert tok_host["meta"][8] == 1.0 and tok_host["meta"][9] == 1.0 and tok_host["meta"][12] == 1.0

    # 3. LSSTAlertStore cross-source merge (ANTARES photo-z preserved when Fink upserts NULL photo-z!)
    st_db = LSSTAlertStore(tmp_path / "merge.db")
    dummy_score = {
        "top_class": "SNIa", "top_prob": 0.88, "top_class_plasticc": "SNIa", "top_prob_plasticc": 0.85,
        "probabilities": {"SNIa": 0.88}, "probabilities_plasticc": {"SNIa": 0.85},
        "superclass_probabilities": {"SN-like": 0.9}, "conformal_set_95": ["SNIa"],
        "conformal_set_size": 1, "conformal_set_95_plasticc": ["SNIa"],
        "mahalanobis_norm_score": 0.6, "is_ood_95": False, "is_ood_99": False,
        "epistemic_jsd": 0.01, "is_class99_anomaly_candidate": False, "n_valid_obs": 5,
    }
    st_db.upsert_alert(
        "171303969926676501", dummy_score,
        {"ra": 150.1, "dec": 2.1, "latest_mjd": 61390.0, "first_mjd": 61385.0,
         "n_dia_sources": 5, "n_forced_sources": 0, "hostgal_photoz": 0.24, "hostgal_photoz_err": 0.04},
        fink_tag="antares:young_rubin_transients",
    )
    st_db.upsert_alert(
        "171303969926676501", {**dummy_score, "n_valid_obs": 20},
        {"ra": 150.1, "dec": 2.1, "latest_mjd": 61392.0, "first_mjd": 61370.0,
         "n_dia_sources": 5, "n_forced_sources": 15, "hostgal_photoz": None, "hostgal_photoz_err": None,
         "tns_name": "SN 2026xyz", "tns_type": "SN Ia"},
        fink_tag="in_tns",
    )
    merged = st_db.get_alert("171303969926676501")
    assert merged is not None
    assert merged["hostgal_photoz"] == pytest.approx(0.24)
    assert merged["hostgal_photoz_err"] == pytest.approx(0.04)
    assert merged["n_forced_sources"] == 15
    assert merged["first_mjd"] == pytest.approx(61370.0) and merged["latest_mjd"] == pytest.approx(61392.0)
    assert merged["tns_name"] == "SN 2026xyz"
    st_db.close()

    # 4. API path-traversal rejection + ANTARES v2 packet in /classify/alert + empty-phot 422 + rate-limit check
    bdir = tmp_path / "v2_sec_onnx"
    bdir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(77)
    m = build_binml_lsst_v2(d_model=32, n_heads=4, n_layers=1, embed_dim=16).eval()
    exp = export_lsst_model_to_onnx(m, bdir / "lsst_v2_s1.onnx", opset=17, verify=False)
    unif = [1.0 / N_CLASSES_LSST_V2] * N_CLASSES_LSST_V2
    (bdir / "lsst_v2_ens3_bundle.json").write_text(json.dumps({
        "bundle_version": "binml-lsst-v2-elasticc2-onnx", "taxonomy": "elasticc2-20class",
        "meta_dim": META_DIM_LSST_V2, "class_names": list(CLASS_NAMES_LSST_V2), "n_members": 1,
        "members": [{
            "seed": 1, "onnx_file": "lsst_v2_s1.onnx", "size_mb": exp["size_mb"],
            "calibration": {"temperature": 1.0, "prior_bias": [0.0] * N_CLASSES_LSST_V2,
                            "nll_before": 1.0, "nll_after": 1.0, "ece_before": 0.01, "ece_after": 0.01, "normalize_logits": True},
            "train_effective_prior": unif,
            "mahalanobis": {"class_means": np.zeros((N_CLASSES_LSST_V2, 16)).tolist(),
                            "precision": np.eye(16).tolist(), "threshold_95": 10.0, "threshold_99": 20.0},
        }],
        "ens_calibration": {"temperature": 1.0, "prior_bias": [0.0] * N_CLASSES_LSST_V2,
                            "nll_before": 1.0, "nll_after": 1.0, "ece_before": 0.01, "ece_after": 0.01, "normalize_logits": False},
        "balanced_prior": unif, "sky_prior": unif, "ens_maha_thresholds": [1.0, 2.0],
        "conformal_q95_balanced": [0.99] * N_CLASSES_LSST_V2, "conformal_q95_sky": [0.99] * N_CLASSES_LSST_V2,
    }))

    cfg = BrokerConfig(
        db_path=tmp_path / "r_sec.db", lsst_db_path=tmp_path / "l_sec.db",
        lsst_onnx_dir=bdir, lsst_auto_poll_minutes=0, rate_limit_rpm=6,
    )
    with TestClient(create_app(BrokerEngine(cfg))) as client:
        assert client.post("/api/v1/lsst/classify/antares-live/ANT..bad").status_code == 400
        assert client.post("/api/v1/lsst/classify/fink-live/.bad").status_code == 400
        # Universal alert endpoint routes ANTARES v2 alerts + catalog_matches with full live_meta!
        r_av2 = client.post("/api/v1/classify/alert", json={
            "packet": {
                "locus_id": "ANT2026uni01", "ra": 150.2, "dec": 1.4,
                "alerts": [{"properties": {
                    "ant_survey": 4, "lsst_diaSource_diaObjectId": 17139990001,
                    "lsst_diaSource_midpointMjdTai": 61390.2, "lsst_diaSource_band": "g",
                    "lsst_diaSource_psfFlux": 3500.0, "lsst_diaSource_psfFluxErr": 110.0,
                }}],
                "catalog_matches": [{"catalog_name": "sdss_gals", "ra": 150.2, "dec": 1.4,
                                     "properties": {"z": 0.18, "zErr": 0.03, "petroMag_r": 21.3}}],
            }
        })
        assert r_av2.status_code == 200
        assert r_av2.json()["live_meta"]["dia_object_id"] == "17139990001"
        assert r_av2.json()["live_meta"]["hostgal_photoz"] == pytest.approx(0.18)

        # Empty Rubin photometry -> 422
        r_empty = client.post("/api/v1/classify/alert", json={"survey": "lsst", "packet": {"sources": []}})
        assert r_empty.status_code == 422

        # Rate limiter enforces cap on /api/v1/classify/roman (burst=6 -> 7th request hits 429!)
        statuses = []
        for _ in range(8):
            resp = client.post("/api/v1/classify/roman", json={
                "packet": {"objectId": "R1", "ra": 10.0, "dec": -10.0,
                           "photometry": [{"mjd": 62000.0, "filter": "F146", "mag": 20.0}]}
            })
            statuses.append(resp.status_code)
        assert 429 in statuses


def test_breaker12_all_regressions(tmp_path):
    """Verify every CRITICAL, HIGH & MEDIUM finding from Breaker #12 is permanently fixed."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    pytest.importorskip("fastapi")
    import json
    from fastapi.testclient import TestClient
    from broker.api import create_app
    from broker.config import BrokerConfig
    from broker.engine import BrokerEngine
    from broker.ingest.antares_lsst import tokenize_antares_v2_lsst_locus
    from broker.lsst_db import LSSTAlertStore
    from pipeline.lsst.onnx_export import export_lsst_model_to_onnx

    # 1. TNS regex mapping accuracy (no 'unknown'->KN, 'supernova'->Dwarf-Nova, 'SN Ib'->SNII, 'SLSN-II'->SLSN-I)
    m_tns = LSSTAlertStore._tns_type_to_expected_classes
    assert m_tns("Unknown transient") is None
    assert m_tns("Known variable") is None
    assert m_tns("Supernova") is None
    assert m_tns("Luminous Red Nova") == ("ILOT",)
    assert m_tns("SLSN-II") == ("SNII",)
    assert m_tns("SLSN-I") == ("SLSN-I",)
    assert m_tns("SN Ib") == ("SNIbc",) and m_tns("SN Ic-BL") == ("SNIbc",)
    assert m_tns("SN IIb") == ("SNII", "SNIbc")
    assert m_tns("SNIa") is not None and "SNIa" in m_tns("SNIa")
    assert m_tns("SNII") == ("SNII",)
    assert m_tns("CV") == ("Dwarf-Nova",)
    assert m_tns("KN") == ("KN",) and m_tns("Kilonova") == ("KN",)

    # 2. ANTARES -9999.0 sentinel fallback + milliquas rmag
    tok_s = tokenize_antares_v2_lsst_locus(
        {"locus_id": "ANT2026sent", "ra": 150.0, "dec": 1.0},
        [{"properties": {"ant_survey": 4, "lsst_diaSource_midpointMjdTai": 61390.0,
                         "lsst_diaSource_band": "r", "lsst_diaSource_psfFlux": 1500.0, "lsst_diaSource_psfFluxErr": 50.0}}],
        [{"catalog_name": "milliquas", "ra": 150.0, "dec": 1.0,
          "properties": {"z": -9999.0, "photoz": 0.42, "petroMag_r": -9999.0, "rmag": 20.5}}],
        use_v2_meta=True,
    )
    assert tok_s["live_meta"]["hostgal_photoz"] == pytest.approx(0.42)
    assert tok_s["meta"][12] == 1.0  # has_host_mag populated from milliquas rmag!

    # 3. map_plasticc_v1_meta8_to_v2_meta15 preserves has_mwebv=0 when mwebv was absent
    m8_no_ebv = encode_lsst_metadata(hostgal_photoz=0.3, mwebv=None, ra_deg=180.0, dec_deg=10.0)
    m15_no_ebv = map_plasticc_v1_meta8_to_v2_meta15(m8_no_ebv[None, :])
    assert m15_no_ebv[0, 3] == 0.0 and m15_no_ebv[0, 4] == 0.0

    # 4. Fink 120-obs -> ANTARES 4-obs merge preserves Fink lc_blob/n_valid_obs/scores + adds ANTARES photo-z & link!
    st = LSSTAlertStore(tmp_path / "b12_merge.db")
    sc_120 = {
        "top_class": "SNIa", "top_prob": 0.94, "top_class_plasticc": "SNIa", "top_prob_plasticc": 0.91,
        "probabilities": {"SNIa": 0.94}, "probabilities_plasticc": {"SNIa": 0.91},
        "superclass_probabilities": {"SN-like": 0.95}, "conformal_set_95": ["SNIa"],
        "conformal_set_size": 1, "conformal_set_95_plasticc": ["SNIa"],
        "mahalanobis_norm_score": 0.55, "is_ood_95": False, "is_ood_99": False,
        "epistemic_jsd": 0.005, "is_class99_anomaly_candidate": False, "n_valid_obs": 120,
    }
    sc_4 = {**sc_120, "top_class": "M-dwarf", "top_prob": 0.45, "n_valid_obs": 4}
    st.upsert_alert(
        "171300001", sc_120,
        {"ra": 150.0, "dec": 1.0, "latest_mjd": 61392.0, "first_mjd": 61350.0,
         "n_dia_sources": 10, "n_forced_sources": 110, "fink_main_label": "SN candidate"},
        raw_photometry={"mjd": list(range(120)), "band": ["r"] * 120, "flux_fluxcal": [10.0] * 120, "flux_err_fluxcal": [1.0] * 120, "detected": [False] * 110 + [True] * 10},
        fink_tag="in_tns",
    )
    st.upsert_alert(
        "171300001", sc_4,
        {"ra": 150.0, "dec": 1.0, "latest_mjd": 61392.0, "first_mjd": 61388.0,
         "n_dia_sources": 4, "n_forced_sources": 0, "hostgal_photoz": 0.19, "hostgal_photoz_err": 0.03,
         "fink_main_label": "ANTARES:ANT2026xyz"},
        raw_photometry={"mjd": [1, 2, 3, 4], "band": ["r"] * 4, "flux_fluxcal": [10.0] * 4, "flux_err_fluxcal": [1.0] * 4, "detected": [True] * 4},
        fink_tag="antares:young_rubin_transients",
    )
    row = st.get_alert("171300001")
    lc = st.get_lightcurve("171300001")
    assert row is not None and lc is not None
    assert row["n_valid_obs"] == 120 and row["n_forced_sources"] == 110 and len(lc["mjd"]) == 120
    assert row["top_class"] == "SNIa" and row["hostgal_photoz"] == pytest.approx(0.19)
    assert row["fink_main_label"] == "ANTARES:ANT2026xyz"
    # Sort by number of observations (`n_obs`) + incremental known-set dedup helpers!
    st.upsert_alert(
        "171300002", {**sc_120, "n_valid_obs": 350},
        {"ra": 150.2, "dec": 1.2, "latest_mjd": 61380.0, "first_mjd": 61340.0,
         "n_dia_sources": 350, "n_forced_sources": 0, "fink_main_label": "ANTARES:ANT2026dense"},
        fink_tag="antares:young_rubin_transients",
    )
    by_obs = st.list_alerts(sort="n_obs")
    assert [r["dia_object_id"] for r in by_obs] == ["171300002", "171300001"]
    known_ant = st.get_known_antares_loci()
    assert "ANT2026dense" in known_ant and "ANT2026xyz" in known_ant
    assert "ANT2026other" not in known_ant and known_ant.get("ANT2026other") is None
    known_fink = st.get_known_fink_objects()
    assert "171300002" not in known_fink  # ANTARES-only row still eligible for Fink forced-phot/TNS enrichment!
    st.close()

    # 5. API tests: malformed prv_candidates->422, Roman routing (R/Z/Y, fid, GAS, Roman-GBTDS), 0-obs->422, save clock, false saved
    bdir = tmp_path / "b12_onnx"
    bdir.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(91)
    m = build_binml_lsst_v2(d_model=32, n_heads=4, n_layers=1, embed_dim=16).eval()
    exp = export_lsst_model_to_onnx(m, bdir / "lsst_v2_s1.onnx", opset=17, verify=False)
    unif = [1.0 / N_CLASSES_LSST_V2] * N_CLASSES_LSST_V2
    (bdir / "lsst_v2_ens3_bundle.json").write_text(json.dumps({
        "bundle_version": "binml-lsst-v2-elasticc2-onnx", "taxonomy": "elasticc2-20class",
        "meta_dim": META_DIM_LSST_V2, "class_names": list(CLASS_NAMES_LSST_V2), "n_members": 1,
        "members": [{
            "seed": 1, "onnx_file": "lsst_v2_s1.onnx", "size_mb": exp["size_mb"],
            "calibration": {"temperature": 1.0, "prior_bias": [0.0] * N_CLASSES_LSST_V2,
                            "nll_before": 1.0, "nll_after": 1.0, "ece_before": 0.01, "ece_after": 0.01, "normalize_logits": True},
            "train_effective_prior": unif,
            "mahalanobis": {"class_means": np.zeros((N_CLASSES_LSST_V2, 16)).tolist(),
                            "precision": np.eye(16).tolist(), "threshold_95": 10.0, "threshold_99": 20.0},
        }],
        "ens_calibration": {"temperature": 1.0, "prior_bias": [0.0] * N_CLASSES_LSST_V2,
                            "nll_before": 1.0, "nll_after": 1.0, "ece_before": 0.01, "ece_after": 0.01, "normalize_logits": False},
        "balanced_prior": unif, "sky_prior": unif, "ens_maha_thresholds": [1.0, 2.0],
        "conformal_q95_balanced": [0.99] * N_CLASSES_LSST_V2, "conformal_q95_sky": [0.99] * N_CLASSES_LSST_V2,
    }))
    cfg = BrokerConfig(
        db_path=tmp_path / "b12_r.db", lsst_db_path=tmp_path / "b12_l.db",
        lsst_onnx_dir=bdir, lsst_auto_poll_minutes=0, rate_limit_rpm=0, admin_token="sec_b12",
    )
    eng = BrokerEngine(cfg)
    eng.db.set_meta("current_day", 24.0)
    hdrs = {"Authorization": "Bearer sec_b12"}
    with TestClient(create_app(eng)) as client:
        # Malformed non-list prv_candidates -> 422 (NOT 500!)
        assert client.post("/api/v1/classify/roman", json={"packet": {"objectId": "X", "ra": 10.0, "dec": 10.0, "prv_candidates": 42}}).status_code == 422
        assert client.post("/api/v1/classify/alert", json={"packet": {"objectId": "X", "ra": 10.0, "dec": 10.0, "prv_candidates": 42}}).status_code == 422

        # Roman R/Z/Y + W146, fid="W146", Roman-GBTDS, explicit gas -> all route cleanly to roman (200)!
        for body in [
            {"packet": {"objectId": "RM1", "ra": 10.0, "dec": -10.0, "photometry": [{"mjd": 62000.0, "filter": "R", "mag": 20.0}, {"mjd": 62001.0, "filter": "W", "mag": 19.5}]}},
            {"packet": {"objectId": "RM2", "ra": 10.0, "dec": -10.0, "diaSources": [{"mjd": 62000.0, "fid": "W146", "mag": 20.0}]}},
            {"packet": {"objectId": "RM3", "survey": "Roman-GBTDS", "ra": 10.0, "dec": -10.0, "photometry": [{"mjd": 62000.0, "filter": "Z", "mag": 20.0}]}},
            {"survey": "gas", "packet": {"objectId": "RM4", "ra": 10.0, "dec": -10.0, "photometry": [{"mjd": 62000.0, "filter": "Y", "mag": 20.0}]}},
        ]:
            rr = client.post("/api/v1/classify/alert", json=body)
            assert rr.status_code == 200 and rr.json()["survey"] == "roman"
        # Unsupported explicit survey -> 422
        assert client.post("/api/v1/classify/alert", json={"survey": "unknown_tel", "packet": {}}).status_code == 422

        # Zero-obs LSST packets -> 422 on ALL 4 endpoints!
        assert client.post("/api/v1/lsst/classify/fink", json={"packet": {}}).status_code == 422
        assert client.post("/api/v1/lsst/classify/fink-api", json={"sources": []}).status_code == 422
        assert client.post("/api/v1/lsst/classify/antares", json={"packet": {}}).status_code == 422
        assert client.post("/api/v1/lsst/classify/dia", json={"packet": {"diaSources": []}}).status_code == 422

        # Admin save=true on Roman alert does NOT overwrite global current_day=24.0!
        rs = client.post("/api/v1/classify/roman", headers=hdrs, json={
            "save": True,
            "packet": {"objectId": "RM_SAVE", "ra": 267.8, "dec": -29.2, "photometry": [{"mjd": 62100.0, "filter": "F146", "mag": 20.0}]},
        })
        assert rs.status_code == 200 and rs.json()["saved"] is True
        assert eng.db.get_meta("current_day") == pytest.approx(24.0)

        # Admin save=true on LSST alert with empty diaObjectId returns saved=False!
        rl = client.post("/api/v1/classify/alert", headers=hdrs, json={
            "save": True,
            "packet": {"sources": [{"r:midpointMjdTai": 61390.0, "r:band": "g", "r:psfFlux": 2000.0, "r:psfFluxErr": 50.0, "r:ra": 150.0, "r:dec": 1.0}]},
        })
        assert rl.status_code == 200 and rl.json()["saved"] is False

        # Sort by number of observations (`sort=n_obs`) accepted on BOTH Rubin/LSST & Roman endpoints!
        assert client.get("/api/v1/lsst/alerts?sort=n_obs").status_code == 200
        assert client.get("/api/v1/lsst/alerts.csv?sort=n_obs").status_code == 200
        assert client.get("/api/v1/alerts?sort=n_obs").status_code == 200

        # Galactic / Extragalactic domain filter on DB + API
        r_gal = client.get("/api/v1/lsst/alerts?domain=galactic")
        r_exg = client.get("/api/v1/lsst/alerts?domain=extragalactic")
        assert r_gal.status_code == 200 and r_exg.status_code == 200
        assert client.get("/api/v1/lsst/alerts?domain=invalid").status_code == 422

        # Rubin/LSST 6-band simulator presets & live preview (Single-Season + Multi-Season Galactic & Extragalactic)
        rp = client.get("/api/v1/lsst/simulate/presets")
        presets = rp.json()["presets"]
        assert rp.status_code == 200 and "snia" in presets and "ulens_binary" in presets
        assert "agn" in presets and "slsn" in presets and "ulens_long" in presets and "eb" in presets
        for etype in ("snia", "ulens_binary", "agn", "ulens_long"):
            rsim = client.post("/api/v1/lsst/simulate/preview", json={"event_type": etype, "seed": 42, "n_steps": 6})
            assert rsim.status_code == 200
            js = rsim.json()
            assert js["survey"] == "lsst" and len(js["score"]["probabilities"]) == N_CLASSES_LSST_V2
            assert len(js["photometry"]["mjd"]) >= 30 and len(js["evolution"]) >= 1
            assert all(0 < point["n_valid_obs"] <= js["score"]["n_valid_obs"] for point in js["evolution"])
            if etype in ("agn", "ulens_long"):
                assert js["multi_season"] is True
                assert js["seasons"]["n_seasons"] >= 2
                assert len(js["seasons"]["solar_gaps_mjd"]) >= 1
                assert js["seasons"]["span_days"] > 450.0

        # LSST CSV upload supports BOTH mag/mag_err AND flux/flux_err natively!
        mag_csv = "band,mjd,mag,mag_err\n" + "\n".join(
            f"{['g','r','i','z'][i%4]},{61000.0 + i*1.5:.2f},{20.5 - 0.8*np.exp(-((i-10)/4.0)**2):.4f},0.02"
            for i in range(24)
        )
        rmag = client.post("/api/v1/lsst/classify/upload", json={"text": mag_csv})
        assert rmag.status_code == 200 and len(rmag.json()["probabilities"]) == N_CLASSES_LSST_V2
        assert len(rmag.json()["photometry"]["mjd"]) == 24

        # Public Sync /refresh endpoint does NOT require admin token (never returns 401!)
        # (Monkeypatch pollers to no-op so unit test stays 100% offline!)
        import broker.lsst_api as lsst_api_mod
        orig_a, orig_f = lsst_api_mod.poll_live_antares_lsst, lsst_api_mod.poll_live_fink_lsst
        try:
            lsst_api_mod.poll_live_antares_lsst = lambda *a, **k: {"scored": 0, "errors": 0}
            lsst_api_mod.poll_live_fink_lsst = lambda *a, **k: {"scored": 0, "errors": 0}
            r_ref = client.post("/api/v1/lsst/refresh")
            assert r_ref.status_code == 200 and r_ref.json()["status"] in ("synced", "fresh", "polling_in_progress")
        finally:
            lsst_api_mod.poll_live_antares_lsst = orig_a
            lsst_api_mod.poll_live_fink_lsst = orig_f

        # Dashboard HTML invariants (exact user design directives)
        html = client.get("/").text
        assert "brand-wordmark" in html and "brand-crest" not in html
        assert 'id="btnTimeline"' not in html and 'id="runsTableBody"' not in html
        assert 'value="ood">Color by: Anomaly / OOD' not in html
        # The public archive has its own tab. A simulation or live-feed status
        # cannot turn these fixed observation dates into a live alert stream.
        assert 'data-view="roman"' in html and 'id="view-roman"' in html
        assert 'id="romanNavTag">Archive' in html and 'id="view-stream"' in html
        assert "COMING SOON" not in html and "activates automatically" not in html
        assert 'id="lsstDomainGroup"' in html and 'id="lsstGraphDomainBadge"' in html
        assert 'id="btnLsstGraphRefresh"' in html and 'id="simSeasonFilterTabs"' in html
        assert 'id="lsstGraphSourceTabs"' not in html and 'id="btnLsstForcedPhot"' not in html
        assert 'id="lsstSearchInput"' not in html and 'id="lsstInspLatency"' not in html
        assert 'data-lcls="__TNS__"' not in html and 'data-lcls=""' not in html
        assert 'id="lsstCutoutImg"' in html and 'id="simSurveyTabs"' in html
        assert 'id="lsstEpochCutoutStrip"' in html and 'id="lsstEpochImgDiff"' in html
        assert '<option value="n_alerts" selected>Most alerts</option>' in html
        assert '<option value="n_obs">Most model inputs</option>' in html
        # Per-epoch cutout endpoint rejects non-numeric dia_source_id cleanly (400)
        r_bad_ds = client.get("/api/v1/lsst/alerts/170019717277810782/cutout?kind=difference&dia_source_id=../etc")
        assert r_bad_ds.status_code == 400
        # Verify ANTARES v2 includes both Extragalactic and Galactic Rubin streams
        from broker.ingest.antares_lsst import DEFAULT_ANTARES_LSST_TAGS, _ANTARES_LSST_QUERY_SPECS
        assert "young_rubin_transients" in DEFAULT_ANTARES_LSST_TAGS
        assert "rubin_galactic_vsx" in DEFAULT_ANTARES_LSST_TAGS
        assert "rubin_galactic_vsx" in _ANTARES_LSST_QUERY_SPECS
        # CSP allows inline ANTARES embed while blocking framing of Bramhaand itself
        csp = client.get("/").headers.get("content-security-policy", "")
        assert "frame-src 'self' https://antares.noirlab.edu" in csp and "frame-ancestors 'none'" in csp


def test_lsst_db_galactic_extragalactic_counts(tmp_path):
    """Verify LSSTAlertStore Galactic vs Extragalactic filters & summary counts."""
    from broker.lsst_db import LSSTAlertStore

    st = LSSTAlertStore(tmp_path / "domain.db")
    base_sc = {
        "top_prob": 0.9, "top_prob_plasticc": 0.9,
        "probabilities": {"SNIa": 0.9}, "probabilities_plasticc": {"SNIa": 0.9},
        "superclass_probabilities": {}, "conformal_set_95": ["SNIa"], "conformal_set_size": 1,
        "conformal_set_95_plasticc": ["SNIa"], "mahalanobis_norm_score": 0.5,
        "is_ood_95": False, "is_ood_99": False, "epistemic_jsd": 0.01,
        "is_class99_anomaly_candidate": False, "n_valid_obs": 50,
    }
    st.upsert_alert("1001", {**base_sc, "top_class": "SNIa", "top_class_plasticc": "SNIa"}, {"ra": 150.0, "dec": 1.0, "latest_mjd": 61380.0})
    st.upsert_alert("1002", {**base_sc, "top_class": "uLens-Binary", "top_class_plasticc": "uLens-Binary"}, {"ra": 267.0, "dec": -29.0, "latest_mjd": 61381.0})
    st.upsert_alert("1003", {**base_sc, "top_class": "RRL", "top_class_plasticc": "RRL"}, {"ra": 268.0, "dec": -28.0, "latest_mjd": 61382.0})
    assert [r["dia_object_id"] for r in st.list_alerts(domain="extragalactic")] == ["1001"]
    assert {r["dia_object_id"] for r in st.list_alerts(domain="galactic")} == {"1002", "1003"}
    assert st.count_alerts(domain="galactic") == 2 and st.count_alerts(domain="extragalactic") == 1
    stats = st.summary_stats()
    assert stats["galactic_count"] == 2 and stats["extragalactic_count"] == 1
    # Coordinate search: decimal degrees, space-separated, sexagesimal, and explicit cone params!
    assert [r["dia_object_id"] for r in st.list_alerts(search="150.0, 1.0")] == ["1001"]
    assert [r["dia_object_id"] for r in st.list_alerts(search="150.0 1.0 0.2")] == ["1001"]
    assert [r["dia_object_id"] for r in st.list_alerts(search="10:00:00 +01:00:00")] == ["1001"]
    assert [r["dia_object_id"] for r in st.list_alerts(ra=267.0, dec=-29.0, radius=0.2)] == ["1002"]
    assert st.count_alerts(search="267.0, -29.0, 2.0") == 2
    st.close()


def test_v21_detection_only_and_obs_cap_augmentations():
    """Verify v2.1 Year-1 Rubin detection-only & sparse obs-cap GPU augmentations stay strictly causal & finite."""
    import torch
    from pipeline.lsst.model_lsst_v2 import apply_lsst_v2_train_augmentations

    bsz, seq = 4, 48
    obs = torch.zeros((bsz, seq, 9), dtype=torch.float32)
    times = torch.linspace(-20.0, 40.0, seq).unsqueeze(0).repeat(bsz, 1)
    bands = (torch.arange(seq) % 6).unsqueeze(0).repeat(bsz, 1)
    valid = torch.ones((bsz, seq), dtype=torch.bool)
    meta = torch.ones((bsz, 15), dtype=torch.float32) * 0.5
    bstats = torch.zeros((bsz, 30), dtype=torch.float32)
    # Only observations at index >= 20 are detections (detected_bool = ch 4)
    obs[:, 20:, 0] = 3.0
    obs[:, 20:, 2] = 2.0
    obs[:, 20:, 3] = 1.0
    obs[:, 20:, 4] = 1.0

    gen = torch.Generator()
    gen.manual_seed(123)
    o2, t2, b2, v2, m2, s2 = apply_lsst_v2_train_augmentations(
        obs, times, bands, valid, meta, bstats,
        detect_only_prob=1.0,
        causal_prefix_prob=0.0,
        pre_crop_prob=0.0,
        band_subset_drop_prob=0.0,
        obs_drop_prob=0.0,
        max_obs_cap_prob=1.0,
        max_obs_range=(4, 8),
        time_jitter_days=0.0,
        generator=gen,
    )
    assert torch.isfinite(o2).all() and torch.isfinite(t2).all() and torch.isfinite(s2).all()
    # Zero non-detections survive!
    assert not (v2[:, :20]).any()
    # Surviving counts strictly within [4, 8] and t=0 re-anchored to first surviving detection
    counts = v2.sum(dim=1)
    assert (counts >= 4).all() and (counts <= 8).all()
    for i in range(bsz):
        t_first = t2[i, v2[i]].min().item()
        assert abs(t_first) < 1e-4


def test_web_ui_all_transients_legend_and_cutout_invariants():
    """Verify the web dashboard includes an in-flow legend covering all 20 Rubin/LSST classes + per-epoch cutouts."""
    from pathlib import Path

    root = Path(__file__).resolve().parents[1]
    html = (root / "broker/web/index.html").read_text(encoding="utf-8")
    js = (root / "broker/web/app.js").read_text(encoding="utf-8")
    assert 'id="lsstClassLegendPanel"' in html
    assert 'id="btnLsstClassLegend"' in html
    assert 'id="skymapClassLegend"' in html
    assert 'id="lsstEpochCutoutStrip"' in html
    assert 'id="btnLsstOpenEpochCutouts"' in html
    assert 'id="lsstEpochLinkDiff"' in html
    assert 'id="lsstXmatchSection"' in html
    assert 'id="btnLsstRunXmatch"' in html
    assert "Stage-0 Detectability Gate" in html
    assert "LSST_CLASS_LEGEND_GROUPS" in js
    assert "runLsstXmatch" in js
    assert "code: 'Flat'" in js
    for cname in CLASS_NAMES_LSST_V2:
        assert f"code: '{cname}'" in js, f"Missing {cname} in LSST_CLASS_LEGEND_GROUPS"


def test_stage0_hierarchical_flat_detectability_gate(tmp_path):
    """Verify Stage-0 Detectability Gate cleanly labels flat/quiescent curves `Flat` with P(Flat) vs P(Active) only."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import json
    import torch
    from broker.lsst_api import _parse_lsst_csv
    from broker.lsst_scorer import OnnxLSSTEnsembleScorer
    from broker.lsst_simulator import LSST_SIM_PRESETS, simulate_lsst_event
    from pipeline.lsst.features_lsst_v2 import assess_lsst_detectability, encode_lsst_metadata_v2, tokenize_lsst_v2_lightcurve
    from pipeline.lsst.model_lsst_v2 import build_binml_lsst_v2
    from pipeline.lsst.onnx_export import export_lsst_model_to_onnx

    # 1. Pure constant AB-magnitude CSV upload -> Flat (Stage-0)
    rng = np.random.default_rng(7)
    lines = ["band,mjd,mag,mag_err"]
    for i in range(28):
        b = ["g", "r", "i", "z"][i % 4]
        m_val = 20.50 + float(rng.normal(0.0, 0.015))
        lines.append(f"{b},{61000.0 + i * 2.5:.3f},{m_val:.4f},0.0200")
    parsed = _parse_lsst_csv("\n".join(lines))
    det_flat = assess_lsst_detectability(parsed["mjd"], parsed["bands"], parsed["flux"], parsed["flux_err"], parsed["detected"])
    assert det_flat["is_flat"] is True
    assert det_flat["stage0_label"] == "Flat"
    assert det_flat["p_flat"] > 0.70 and abs(det_flat["p_flat"] + det_flat["p_active"] - 1.0) < 1e-4

    # 2. Simulated `flat` Rubin preset -> Flat; active `snia` preset -> Active
    assert "flat" in LSST_SIM_PRESETS
    sim_flat = simulate_lsst_event("flat", seed=42)
    det_sf = assess_lsst_detectability(sim_flat["mjd"], sim_flat["bands"], sim_flat["flux"], sim_flat["flux_err"], sim_flat["detected"])
    assert det_sf["is_flat"] is True

    sim_sn = simulate_lsst_event("snia", seed=42)
    det_sn = assess_lsst_detectability(sim_sn["mjd"], sim_sn["bands"], sim_sn["flux"], sim_sn["flux_err"], sim_sn["detected"])
    assert det_sn["is_flat"] is False and det_sn["stage0_label"] == "Active" and det_sn["p_active"] > 0.90

    # 3. Smart sparse rules:
    #    (a) 3-epoch bright multi-night Type II-P supernova plateau (>15 sigma, 6d span) MUST stay Active!
    det_plat = assess_lsst_detectability(
        np.array([61000.0, 61003.0, 61006.0]),
        ["r", "r", "r"],
        np.array([120.0, 122.0, 119.0]),
        np.array([8.0, 8.0, 8.0]),
        np.array([True, True, True]),
    )
    assert det_plat["is_flat"] is False and det_plat["stage0_label"] == "Active"

    #    (b) Single-epoch Rubin detection (zero temporal baseline) -> Flat (Needs more data points)
    det_1ep = assess_lsst_detectability(
        np.array([61000.0]), ["r"], np.array([60.0]), np.array([8.0]), np.array([True])
    )
    assert det_1ep["is_flat"] is True and det_1ep["gate_reason"] == "single_epoch_needs_more_data"

    #    (c) Rubin 30-min same-night paired visit (span < 0.5d, modest SNR) -> Flat (Needs more data points)
    det_pair = assess_lsst_detectability(
        np.array([61000.0, 61000.02]), ["r", "r"], np.array([70.0, 73.0]), np.array([8.0, 8.0]), np.array([True, True])
    )
    assert det_pair["is_flat"] is True and det_pair["gate_reason"] == "single_night_pair_needs_more_data"

    #    (d) Sparse 3-epoch low-SNR constant flux residual (chi2_const_red < 1.5, SNR < 12) -> Flat
    det_sc = assess_lsst_detectability(
        np.array([61000.0, 61003.0, 61006.0]),
        ["r", "r", "r"],
        np.array([60.0, 62.0, 59.0]),
        np.array([8.0, 8.0, 8.0]),
        np.array([True, True, True]),
    )
    assert det_sc["is_flat"] is True and det_sc["gate_reason"] == "sparse_constant_flux"

    #    (d2) 5-obs across only 2 nights with flat flux (real Rubin 170631065559892361 regression) -> Flat!
    det_2n = assess_lsst_detectability(
        np.array([61227.173, 61227.199, 61234.197, 61234.199, 61234.224]),
        ["i", "z", "i", "i", "z"],
        np.array([48.78, 91.74, 68.12, 65.43, 95.74]),
        np.array([8.71, 15.89, 11.02, 11.57, 17.24]),
        np.array([True, True, True, True, True]),
    )
    assert det_2n["is_flat"] is True and det_2n["n_nights"] == 2 and det_2n["gate_reason"] == "two_nights_flat_needs_more_data"

    #    (e) 2-epoch multi-night rising transient (brightening > 8 sigma across 3 nights!) -> Active!
    det_rise = assess_lsst_detectability(
        np.array([61000.0, 61003.0]),
        ["r", "r"],
        np.array([50.0, 145.0]),
        np.array([7.0, 7.0]),
        np.array([True, True]),
    )
    assert det_rise["is_flat"] is False and det_rise["stage0_label"] == "Active"

    # 4. End-to-end ONNX scorer: Flat returns ONLY `{"Flat", "Active"}` probabilities and suppresses OOD!
    model = build_binml_lsst_v2(d_model=32, n_heads=2, n_layers=1, embed_dim=16)
    bdir = tmp_path / "v2_flat_bundle"
    bdir.mkdir()
    export_lsst_model_to_onnx(model, bdir / "m1.onnx", opset=17, verify=False)
    pi = (np.ones(N_CLASSES_LSST_V2) / N_CLASSES_LSST_V2).tolist()
    bundle = {
        "bundle_version": "binml-lsst-v2-test",
        "taxonomy": "elasticc2-20class",
        "meta_dim": 15,
        "class_names": list(CLASS_NAMES_LSST_V2),
        "n_members": 1,
        "members": [{
            "seed": 1,
            "onnx_file": "m1.onnx",
            "calibration": {"temperature": 1.0, "prior_bias": [0.0] * N_CLASSES_LSST_V2, "nll_before": 1.0, "nll_after": 1.0, "ece_before": 0.1, "ece_after": 0.1, "normalize_logits": True},
            "train_effective_prior": pi,
            "mahalanobis": {"class_means": np.zeros((N_CLASSES_LSST_V2, 16)).tolist(), "precision": np.eye(16).tolist(), "threshold_95": 10.0, "threshold_99": 20.0},
        }],
        "ens_calibration": {"temperature": 1.0, "prior_bias": [0.0] * N_CLASSES_LSST_V2, "nll_before": 1.0, "nll_after": 1.0, "ece_before": 0.1, "ece_after": 0.1, "normalize_logits": False},
        "balanced_prior": pi,
        "sky_prior": pi,
        "ens_maha_thresholds": [1.0, 1.4],
        "conformal_q95_balanced": [0.95] * N_CLASSES_LSST_V2,
        "conformal_q95_sky": [0.95] * N_CLASSES_LSST_V2,
    }
    (bdir / "lsst_v2_ens3_bundle.json").write_text(json.dumps(bundle))
    sc = OnnxLSSTEnsembleScorer(bdir)

    mv = encode_lsst_metadata_v2(ra_deg=150.0, dec_deg=1.0)
    tok_flat = tokenize_lsst_v2_lightcurve(sim_flat["mjd"], sim_flat["bands"], sim_flat["flux"], sim_flat["flux_err"], sim_flat["detected"], meta_vec=mv)
    res_flat = sc.score_one(tok_flat)
    assert res_flat["top_class"] == "Flat"
    assert res_flat["suppress_probabilities"] is True
    assert set(res_flat["probabilities"].keys()) == {"Flat", "Active"}
    assert res_flat["is_ood_95"] is False and res_flat["is_class99_anomaly_candidate"] is False

    tok_sn = tokenize_lsst_v2_lightcurve(sim_sn["mjd"], sim_sn["bands"], sim_sn["flux"], sim_sn["flux_err"], sim_sn["detected"], meta_vec=mv)
    res_sn = sc.score_one(tok_sn)
    assert res_sn["top_class"] != "Flat"
    assert res_sn["suppress_probabilities"] is False
    assert len(res_sn["probabilities"]) == N_CLASSES_LSST_V2


def test_lsst_v21_fixconf_and_v32_catalog_fusion_parity_and_edge_cases(tmp_path):
    """Verify FixConf bundle loading, exact PyTorch parity, and edge-case hardening of v3.2 `refine_with_catalogs`."""
    pytest.importorskip("onnx")
    pytest.importorskip("onnxruntime")
    import json
    import math
    from pathlib import Path
    import torch.nn as nn
    from broker.lsst_scorer import OnnxLSSTEnsembleScorer
    from pipeline.lsst.classes_lsst import CLASS_NAMES_LSST, N_CLASSES_LSST
    from pipeline.lsst.model_lsst import BinMLv6LSST
    from pipeline.lsst.onnx_export import export_lsst_model_to_onnx

    # 1. Build a tiny v2 bundle WITHOUT gaia_wise_fusion_v32.json -> refine_with_catalogs returns None
    bdir = tmp_path / "v2_v32_test"
    bdir.mkdir()
    torch.manual_seed(32)
    m_v2 = build_binml_lsst_v2(d_model=32, n_heads=2, n_layers=1, embed_dim=16).eval()
    export_lsst_model_to_onnx(m_v2, bdir / "m1.onnx", opset=17, verify=False)
    pi = (np.ones(N_CLASSES_LSST_V2) / N_CLASSES_LSST_V2).tolist()
    bundle = {
        "bundle_version": "binml-lsst-v2.1-fixconf-v32-onnx",
        "taxonomy": "elasticc2-20class",
        "meta_dim": 15,
        "class_names": list(CLASS_NAMES_LSST_V2),
        "n_members": 1,
        "members": [{
            "seed": 1,
            "onnx_file": "m1.onnx",
            "calibration": {"temperature": 1.0, "prior_bias": [0.0] * N_CLASSES_LSST_V2, "nll_before": 1.0, "nll_after": 1.0, "ece_before": 0.05, "ece_after": 0.01, "normalize_logits": True},
            "train_effective_prior": pi,
            "mahalanobis": {"class_means": np.zeros((N_CLASSES_LSST_V2, 16)).tolist(), "precision": np.eye(16).tolist(), "threshold_95": 10.0, "threshold_99": 20.0},
        }],
        "ens_calibration": {"temperature": 1.0, "prior_bias": [0.0] * N_CLASSES_LSST_V2, "nll_before": 1.0, "nll_after": 1.0, "ece_before": 0.05, "ece_after": 0.01, "normalize_logits": False},
        "balanced_prior": pi,
        "sky_prior": pi,
        "ens_maha_thresholds": [1.0, 1.4],
        "conformal_q95_balanced": [0.95] * N_CLASSES_LSST_V2,
        "conformal_q95_sky": [0.96] * N_CLASSES_LSST_V2,
    }
    (bdir / "lsst_v2_ens3_bundle.json").write_text(json.dumps(bundle))
    sc_no_v32 = OnnxLSSTEnsembleScorer(bdir)
    assert sc_no_v32.v32_fusion is None
    probs_ok = {c: 1.0 / N_CLASSES_LSST_V2 for c in CLASS_NAMES_LSST_V2}
    probs_ok["SNIa"] = 0.5
    assert sc_no_v32.refine_with_catalogs(probs_ok, gaia={"sep_arcsec": 0.4}) is None

    # 2. Build PyTorch reference g_net/w_net, serialize to gaia_wise_fusion_v32.json, and check exact parity!
    torch.manual_seed(600)
    g_net = nn.Sequential(
        nn.Linear(16, 48), nn.LayerNorm(48), nn.GELU(approximate="tanh"), nn.Identity(),
        nn.Linear(48, 32), nn.GELU(approximate="tanh"), nn.Identity(), nn.Linear(32, N_CLASSES_LSST_V2),
    ).eval()
    w_net = nn.Sequential(
        nn.Linear(12, 24), nn.LayerNorm(24), nn.GELU(approximate="tanh"), nn.Identity(),
        nn.Linear(24, N_CLASSES_LSST_V2),
    ).eval()
    temp = 0.88
    state_dict = {f"g_net.{k}": v.detach().cpu().numpy().tolist() for k, v in g_net.state_dict().items()}
    state_dict.update({f"w_net.{k}": v.detach().cpu().numpy().tolist() for k, v in w_net.state_dict().items()})
    (bdir / "gaia_wise_fusion_v32.json").write_text(json.dumps({
        "version": "binml-lsst-v3.2-factored-gaia-wise-test",
        "gaia_max_sep": 2.0,
        "wise_max_sep": 3.0,
        "members": [{"seed": 600, "temp": temp, "state": state_dict}],
    }))
    sc = OnnxLSSTEnsembleScorer(bdir)
    assert sc.v32_fusion is not None and len(sc.v32_fusion["members"]) == 1

    gaia_in = {"sep_arcsec": 0.4, "g_mag": 19.5, "bp_rp": 0.8, "plx_snr": 2.1, "pm": 5.0, "ruwe": 1.1, "p_star": 0.1, "p_gal": 0.8, "p_qso": 0.1, "is_var": False}
    wise_in = {"sep_arcsec": 1.1, "w1": 15.2, "w2": 14.5, "w3": 12.0, "ext_flg": 1}
    res_np = sc.refine_with_catalogs(probs_ok, gaia=gaia_in, wise=wise_in, n_obs=15, jsd=0.02, maha_norm=0.7, abs_sin_b=0.45)
    assert res_np is not None and res_np["catalogs_used"] == ["GAIA_DR3", "ALLWISE"]

    with torch.no_grad():
        p_t = torch.tensor([probs_ok[c] for c in CLASS_NAMES_LSST_V2], dtype=torch.float32)
        p_t = p_t / p_t.sum()
        log_p_t = torch.log(p_t.clamp(1e-7, 1.0))
        g_t = torch.tensor([1.0, 0.4 / 2.0, 1.0, (19.5 - 19.0) / 3.0, 0.8 / 2.0, 2.1 / 10.0, math.log1p(5.0) / 4.0, 0.1, 0.1, 0.8, 0.1, 0.0], dtype=torch.float32)
        w_t = torch.tensor([1.0, 1.1 / 3.0, (15.2 - 15.0) / 3.0, 0.7, (14.5 - 12.0) / 3.0, 1.0, 1.0, (19.5 - 15.2 - 3.0) / 2.0], dtype=torch.float32)
        s_t = torch.tensor([math.log1p(15.0) / 4.0, 0.02, 0.7, 0.45], dtype=torch.float32)
        z_t = (log_p_t + g_net(torch.cat([g_t, s_t])) + w_net(torch.cat([w_t, s_t]))) / temp
        p_ref = torch.softmax(z_t.double(), dim=-1).numpy()
    p_got = np.array([res_np["probabilities"][c] for c in CLASS_NAMES_LSST_V2], dtype=np.float64)
    np.testing.assert_allclose(p_got, p_ref, atol=2e-5)

    # 3. Edge-case hardening: NaN/Inf, negative n_obs/sep, boundary sep, missing keys, zero probs, string values, no g_mag leak
    assert sc.refine_with_catalogs(probs_ok, gaia={"sep_arcsec": 5.0}, wise={"sep_arcsec": 5.0}) is None
    assert sc.refine_with_catalogs(probs_ok, gaia={"sep_arcsec": -0.5}, wise={"sep_arcsec": -1.0}) is None
    assert sc.refine_with_catalogs(probs_ok, gaia={}, wise={}) is None
    assert sc.refine_with_catalogs({c: 0.0 for c in CLASS_NAMES_LSST_V2}, gaia={"sep_arcsec": 0.5}) is None
    assert sc.refine_with_catalogs(probs_ok, gaia={"sep_arcsec": "bad"}, wise={"sep_arcsec": "N/A"}) is None

    for kw in [
        dict(probs_sky=probs_ok, gaia={"sep_arcsec": 0.0}, wise={"sep_arcsec": 0.0}),
        dict(probs_sky=probs_ok, gaia={"sep_arcsec": 2.0}),
        dict(probs_sky=probs_ok, gaia={"sep_arcsec": 0.5}, n_obs=-10),
        dict(probs_sky=probs_ok, gaia={"sep_arcsec": 0.5, "g_mag": float("nan"), "bp_rp": float("inf"), "p_star": float("nan"), "p_gal": float("inf")}),
        dict(probs_sky=probs_ok, wise={"sep_arcsec": 0.5, "w1": float("nan"), "w2": float("inf"), "ext_flg": float("nan")}),
        dict(probs_sky=probs_ok, gaia={"sep_arcsec": 0.5}, jsd=float("nan"), maha_norm=float("inf"), abs_sin_b=float("nan")),
        dict(probs_sky={**probs_ok, "SNIa": float("nan"), "SNII": -0.5}, gaia={"sep_arcsec": 0.5}),
        dict(probs_sky=probs_ok, gaia={"sep_arcsec": "0.5", "g_mag": "bad", "is_var": "false"}, wise={"sep_arcsec": "1.0", "w1": "15.1", "ext_flg": "1"}),
    ]:
        out = sc.refine_with_catalogs(**kw)
        assert out is not None
        pvals = list(out["probabilities"].values())
        assert all(math.isfinite(v) for v in pvals) and abs(sum(pvals) - 1.0) < 1e-3

    # Unmatched Gaia (sep=5.0) must NOT leak g_mag into AllWISE G - W1 feature!
    r_leak = sc.refine_with_catalogs(probs_ok, gaia={"sep_arcsec": 5.0, "g_mag": 18.0}, wise={"sep_arcsec": 1.0, "w1": 15.0})
    r_wise = sc.refine_with_catalogs(probs_ok, gaia=None, wise={"sep_arcsec": 1.0, "w1": 15.0})
    assert r_leak is not None and r_wise is not None and r_leak["probabilities"] == r_wise["probabilities"]

    # 4. v1 scorer returns None from refine_with_catalogs even if a v32 file is present
    bdir_v1 = tmp_path / "v1_test"
    bdir_v1.mkdir()
    m_v1 = BinMLv6LSST(n_classes=N_CLASSES_LSST, meta_dim=8, d_model=32, n_heads=2, n_layers=1, embed_dim=16).eval()
    export_lsst_model_to_onnx(m_v1, bdir_v1 / "m1.onnx", opset=17, verify=False)
    pi1 = (np.ones(N_CLASSES_LSST) / N_CLASSES_LSST).tolist()
    (bdir_v1 / "lsst_ens3_bundle.json").write_text(json.dumps({
        "bundle_version": "binml-lsst-v1-onnx", "taxonomy": "plasticc-14class", "meta_dim": 8,
        "class_names": list(CLASS_NAMES_LSST), "n_members": 1,
        "members": [{"seed": 1, "onnx_file": "m1.onnx",
                     "calibration": {"temperature": 1.0, "prior_bias": [0.0] * N_CLASSES_LSST, "nll_before": 1.0, "nll_after": 1.0, "ece_before": 0.1, "ece_after": 0.1, "normalize_logits": True},
                     "train_effective_prior": pi1,
                     "mahalanobis": {"class_means": np.zeros((N_CLASSES_LSST, 16)).tolist(), "precision": np.eye(16).tolist(), "threshold_95": 10.0, "threshold_99": 20.0}}],
        "ens_calibration": {"temperature": 1.0, "prior_bias": [0.0] * N_CLASSES_LSST, "nll_before": 1.0, "nll_after": 1.0, "ece_before": 0.1, "ece_after": 0.1, "normalize_logits": False},
        "plasticc_prior": pi1, "sky_prior": pi1, "ens_maha_thresholds": [1.0, 1.4],
        "conformal_q95_plasticc": [0.95] * N_CLASSES_LSST, "conformal_q95_sky": [0.95] * N_CLASSES_LSST,
    }))
    (bdir_v1 / "gaia_wise_fusion_v32.json").write_text((bdir / "gaia_wise_fusion_v32.json").read_text())
    sc_v1 = OnnxLSSTEnsembleScorer(bdir_v1)
    assert sc_v1.is_v2 is False
    assert sc_v1.refine_with_catalogs({c: 1.0 / N_CLASSES_LSST for c in CLASS_NAMES_LSST}, gaia={"sep_arcsec": 0.5}) is None

    # 5. If real local FixConf + v3.2 production bundle exists, verify finite conformal thresholds & live load
    prod_dir = Path(__file__).resolve().parents[1] / "models" / "lsst_v21_onnx"
    if (prod_dir / "lsst_v2_ens3_bundle.json").is_file() and (prod_dir / "lsst_v2_s1.onnx").is_file():
        sc_prod = OnnxLSSTEnsembleScorer(prod_dir)
        assert sc_prod.is_v2 is True and sc_prod.v32_fusion is not None
        assert np.all(np.isfinite(sc_prod.q95_sky)) and np.all(np.isfinite(sc_prod.q95_plasticc))
        r_prod = sc_prod.refine_with_catalogs(probs_ok, gaia=gaia_in, wise=wise_in)
        assert r_prod is not None and r_prod["conformal_set_size"] >= 1









