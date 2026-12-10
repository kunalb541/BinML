"""Unit tests for Phase 1 live-engine upgrades:
- Vectorised bin_band() parity
- IncrementalEventBins 2-day chunk parity (including 12.1-min sub-epoch multi-hits,
  bin-straddling chunks, O(1) shift_baseline, and zlib serialization)
- Classifier.predict_batch() / predict_tokens_batch() / batched predict_evolution()
- OnnxBinMLv5 wrapper mathematical parity with BinMLv5 (PyTorch-level, no onnx dep needed)
"""
from __future__ import annotations

import numpy as np
import pytest

import binml
from binml.onnx_export import build_onnx_wrapper
from binml.preprocess import BAND_BINS, IncrementalEventBins, bin_band, to_tokens


def _make_dense_event(seed: int = 0, cadence_min: float = 12.1, m_base: float = 20.5):
    rng = np.random.default_rng(seed)
    t146 = np.arange(0.0, 72.0, cadence_min / (60.0 * 24.0))
    # Impose two ~6-hour RMDC26-like observing pauses
    keep = ~(((t146 > 18.2) & (t146 < 18.45)) | ((t146 > 44.1) & (t146 < 44.36)))
    t146 = t146[keep]
    # PSPL + sharp binary caustic spike
    u = np.hypot(0.18, (t146 - 34.0) / 14.0)
    amp = (u**2 + 2.0) / (u * np.sqrt(u**2 + 4.0))
    spike = 1.15 * np.exp(-0.5 * ((t146 - 35.8) / 0.14) ** 2)
    m146 = m_base - 2.5 * np.log10(amp) - spike + rng.normal(0.0, 0.015, t146.size)

    t087 = np.arange(0.1, 72.0, 0.25)
    u87 = np.hypot(0.18, (t087 - 34.0) / 14.0)
    m087 = (m_base + 1.1) - 2.5 * np.log10((u87**2 + 2.0) / (u87 * np.sqrt(u87**2 + 4.0))) + rng.normal(0.0, 0.03, t087.size)

    t213 = np.arange(0.15, 72.0, 0.25)
    u213 = np.hypot(0.18, (t213 - 34.0) / 14.0)
    m213 = (m_base - 0.6) - 2.5 * np.log10((u213**2 + 2.0) / (u213 * np.sqrt(u213**2 + 4.0))) + rng.normal(0.0, 0.02, t213.size)
    return {"F146": (t146, m146), "F087": (t087, m087), "F213": (t213, m213)}, m_base


def test_incremental_bins_matches_full_bin_band_on_2day_chunks():
    bands, m_base = _make_dense_event(seed=42, cadence_min=12.1)
    full_tok = to_tokens(bands, m_base_ref=m_base, t_start=0.0)

    inc = IncrementalEventBins(m_base_ref=m_base, t_start=0.0)
    # Feed non-aligned 2-day chunks (1.97d steps deliberately straddle 2-hr bin boundaries)
    edges = np.arange(0.0, 74.0, 1.97)
    for lo, hi in zip(edges[:-1], edges[1:]):
        chunk = {}
        for b, (t, m) in bands.items():
            sel = (t >= lo) & (t < hi)
            if np.any(sel):
                chunk[b] = (t[sel], m[sel])
        if chunk:
            inc.update(chunk)
        # Round-trip compact binary serialization every few chunks
        if int(lo) % 10 == 0:
            blob = inc.to_bytes()
            assert len(blob) < 15000  # <= ~12 KB even at full 72d season (~1.2 GB / 100k stars)
            inc = IncrementalEventBins.from_bytes(blob)

    inc_tok = inc.to_tokens()
    assert inc_tok.n_points == full_tok.n_points
    for b in BAND_BINS:
        np.testing.assert_allclose(inc_tok.frac[b], full_tok.frac[b], atol=1e-6, rtol=0)
        np.testing.assert_allclose(inc_tok.feat[b], full_tok.feat[b], atol=1e-5, rtol=0, equal_nan=True)


def test_incremental_bins_shift_baseline_exact():
    bands, m_base = _make_dense_event(seed=7, cadence_min=15.0)
    inc = IncrementalEventBins(m_base_ref=m_base + 0.47, t_start=0.0)
    # Ingest first 30 days with biased baseline, then correct baseline, then ingest remaining 42 days
    first = {b: (t[t < 30.0], m[t < 30.0]) for b, (t, m) in bands.items()}
    rest = {b: (t[t >= 30.0], m[t >= 30.0]) for b, (t, m) in bands.items()}
    inc.update(first)
    inc.shift_baseline(m_base)
    inc.update(rest)

    ref_tok = to_tokens(bands, m_base_ref=m_base, t_start=0.0)
    inc_tok = inc.to_tokens()
    for b in BAND_BINS:
        np.testing.assert_allclose(inc_tok.feat[b], ref_tok.feat[b], atol=1e-5, rtol=0, equal_nan=True)


def test_predict_batch_matches_single_predict_and_evolution():
    clf = binml.Classifier(weights="gapaware")
    events, bases = [], []
    for seed in (1, 2, 3, 4):
        ev, mb = _make_dense_event(seed=seed)
        if seed == 3:
            ev = {"F146": ev["F146"]}  # F146-only case
        events.append(ev)
        bases.append(mb)

    singles = [clf.predict(ev, m_base_ref=mb, t_start=0.0) for ev, mb in zip(events, bases)]
    batched = clf.predict_batch(events, m_base_refs=bases, t_starts=[0.0] * len(events), batch_size=2)

    assert len(batched) == len(singles)
    for s, b in zip(singles, batched):
        assert s.label == b.label
        for cls in binml.CLASS_NAMES:
            assert abs(s.probabilities[cls] - b.probabilities[cls]) < 1e-5

    days, evo = clf.predict_evolution(events[0], m_base_ref=bases[0], t_start=0.0, n_steps=8)
    assert days.shape == (8,)
    assert evo.shape == (8, 6)
    np.testing.assert_allclose(evo.sum(axis=1), 1.0, atol=1e-5)


def test_onnx_wrapper_matches_pytorch_forward():
    import torch

    clf = binml.Classifier(weights="gapaware")
    wrapper = build_onnx_wrapper(clf._net, mag_scale=clf._mag_scale)

    ev3, mb3 = _make_dense_event(seed=11)
    ev1 = {"F146": ev3["F146"]}
    toks = [to_tokens(ev3, m_base_ref=mb3, t_start=0.0), to_tokens(ev1, m_base_ref=mb3, t_start=0.0)]
    ref = clf.predict_probs_batch(toks)

    tensors = {}
    for b in BAND_BINS:
        x = np.stack([t.feat[b] for t in toks], axis=0).astype(np.float32)
        fr = np.stack([t.frac[b] for t in toks], axis=0).astype(np.float32)
        obs = np.isfinite(x[:, :, 0]).astype(np.float32)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        tensors[b] = torch.tensor(np.concatenate([x / clf._mag_scale, fr[:, :, None], obs[:, :, None]], axis=2))

    with torch.inference_mode():
        got = wrapper(tensors["F146"], tensors["F087"], tensors["F213"]).numpy()

    np.testing.assert_allclose(got, ref, atol=1e-5, rtol=0)


def test_incremental_bins_idempotent_on_duplicate_closed_bin_history():
    """Re-delivering overlapping Kafka prv_candidates into pruned closed bins must not inflate frac."""
    bands, m_base = _make_dense_event(seed=99, cadence_min=15.0)
    # Create a half-observed Day 0-2 window (every 2nd epoch -> frac ~ 0.5)
    t146, m146 = bands["F146"]
    w1 = (t146 >= 0.0) & (t146 < 2.0)
    t_early, m_early = t146[w1][::2], m146[w1][::2]
    w2 = (t146 >= 10.0) & (t146 < 12.0)  # advances well past open_tail_bins=4 -> closes bins 0..23

    inc = IncrementalEventBins(m_base_ref=m_base, t_start=0.0, open_tail_bins=4)
    inc.update({"F146": (t_early, m_early)})
    inc.update({"F146": (t146[w2], m146[w2])})
    snap_feat = inc.feat["F146"][:24].copy()
    snap_frac = inc.frac["F146"][:24].copy()
    snap_n = inc.n_points["F146"]

    # Re-deliver the exact Day 0-2 history (simulating RAPID/ZTF prv_candidates)
    added = inc.update({"F146": (t_early, m_early)})
    assert added["F146"] == 0
    assert inc.n_points["F146"] == snap_n
    np.testing.assert_allclose(inc.frac["F146"][:24], snap_frac, atol=0)
    np.testing.assert_allclose(inc.feat["F146"][:24], snap_feat, atol=0, equal_nan=True)


def test_incremental_bins_from_bytes_rejects_corrupt_or_oversized_blob():
    import zlib

    # Zip-bomb guard
    bomb = zlib.compress(b"\x00" * 400_000, level=9)
    with pytest.raises(ValueError, match="maximum allowed"):
        IncrementalEventBins.from_bytes(bomb)

    # Bad header guard
    with pytest.raises(ValueError, match="header"):
        IncrementalEventBins.from_bytes(zlib.compress(b"NOTBINML"))


def test_predict_evolution_handles_pre_window_points_without_raising():
    clf = binml.Classifier(weights="gapaware")
    # Pre-window points at t=-2..-1, then real observations starting at day 12
    t = np.concatenate([np.array([-2.0, -1.0]), np.arange(12.0, 40.0, 0.02)])
    m = np.full_like(t, 20.0)
    days, evo = clf.predict_evolution({"F146": (t, m)}, m_base_ref=20.0, t_start=0.0, n_steps=12)
    assert days.shape == (12,)
    assert np.all(np.isnan(evo[0]))      # day 6: only pre-window points -> NaN, no crash
    assert np.all(np.isfinite(evo[-1]))  # day 72: valid prediction


def test_incremental_bins_open_bin_redelivery_deduplication_and_bmlb03():
    """Re-delivering exact epochs inside an OPEN (unpruned) bin must be idempotent across BMLB03."""
    t = np.arange(0.01, 0.08, 0.0084)  # stays inside bin 0 (0..0.0833 d)
    m = 20.0 - 0.1 * np.sin(20.0 * t)
    inc = IncrementalEventBins(m_base_ref=20.0, t_start=0.0, open_tail_bins=4)
    added1 = inc.update({"F146": (t, m)})
    assert added1["F146"] == t.size
    blob = inc.to_bytes()
    inc2 = IncrementalEventBins.from_bytes(blob)

    # Re-deliver exact same timestamps + 1 new point in same open bin
    t_dup = np.concatenate([t, [0.081]])
    m_dup = np.concatenate([m, [19.85]])
    added2 = inc2.update({"F146": (t_dup, m_dup)})
    assert added2["F146"] == 1

    # Compare against direct full binning (exact parity on n_points, frac, and feat)
    ref = to_tokens({"F146": (t_dup, m_dup)}, m_base_ref=20.0, t_start=0.0)
    got = inc2.to_tokens()
    assert inc2.n_points["F146"] == ref.n_points["F146"]
    np.testing.assert_allclose(got.frac["F146"], ref.frac["F146"], atol=1e-6)
    np.testing.assert_allclose(got.feat["F146"], ref.feat["F146"], atol=1e-5, equal_nan=True)


def test_classifier_diagnostics_calibration_ensemble_and_onnx_wrapper():
    import torch

    clf = binml.Classifier(weights="gapaware")
    ev, mb = _make_dense_event(seed=55)
    tok = to_tokens(ev, m_base_ref=mb, t_start=0.0)
    diag = clf.predict_diagnostics_batch([tok])

    assert diag.probs.shape == (1, 6)
    assert diag.logits.shape == (1, 6)
    assert diag.pooled.shape == (1, 96)
    assert diag.energy.shape == (1,) and np.isfinite(diag.energy[0])
    assert diag.entropy.shape == (1,) and 0.0 <= diag.entropy[0] <= np.log(6) + 1e-5

    # ONNX diagnostics wrapper matches PyTorch (probs, logits, pooled)
    wrapper = build_onnx_wrapper(clf._net, mag_scale=clf._mag_scale, return_diagnostics=True)
    tensors = {}
    for b in BAND_BINS:
        x = tok.feat[b][None, :, :].astype(np.float32)
        fr = tok.frac[b][None, :].astype(np.float32)
        obs = np.isfinite(x[:, :, 0]).astype(np.float32)
        x = np.nan_to_num(x, nan=0.0, posinf=0.0, neginf=0.0)
        tensors[b] = torch.tensor(np.concatenate([x / clf._mag_scale, fr[:, :, None], obs[:, :, None]], axis=2))
    with torch.inference_mode():
        p_w, l_w, pool_w = wrapper(tensors["F146"], tensors["F087"], tensors["F213"])
    np.testing.assert_allclose(p_w.numpy(), diag.probs, atol=1e-5)
    np.testing.assert_allclose(l_w.numpy(), diag.logits, atol=1e-5)
    np.testing.assert_allclose(pool_w.numpy(), diag.pooled, atol=1e-5)

    # Temperature + prior_bias calibration transforms raw logits accurately
    bias = [0.2, -0.1, 0.3, 0.0, -0.2, 0.1]
    clf_cal = binml.Classifier(weights="gapaware", temperature=0.895, prior_bias=bias)
    diag_cal = clf_cal.predict_diagnostics_batch([tok])
    scaled = diag.logits[0] / 0.895 + np.asarray(bias)
    expected_p = np.exp(scaled - scaled.max())
    expected_p /= expected_p.sum()
    np.testing.assert_allclose(diag_cal.probs[0], expected_p, atol=1e-5)

    # Multi-checkpoint ensemble produces epistemic_std
    clf_ens = binml.Classifier(weights=["gapaware", "shipped"])
    assert clf_ens.n_ensemble == 2
    diag_ens = clf_ens.predict_diagnostics_batch([tok])
    assert diag_ens.epistemic_std is not None and diag_ens.epistemic_std[0] >= 0.0


