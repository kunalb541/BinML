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
