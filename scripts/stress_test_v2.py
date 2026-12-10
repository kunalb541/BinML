#!/usr/bin/env python3
"""Massive-Scale Exact Streaming Stress-Test, Cascade & Probability Audit Engine for BinML v2.2.

Evaluates a calibrated `BinMLv6` checkpoint across hundreds of strictly unseen `.npz` shards
(e.g., 360 unseen S3 shards = 3,600,000 events) using **exact additive sufficient statistics**
so shards can be scored locally or fanned out across 4-10 parallel Modal GPUs and merged with
ZERO approximation error!

Full Scientific Evaluation Suite:
  1. **Unweighted & Horvitz-Thompson (`1/keep_prob`) Population-Reweighted 10x10 Metrics:**
     Precision, Recall, F1, Macro-F1, Accuracy, and exact confusion matrices.
  2. **Hierarchical Cascade Evaluation (Stage 0 -> Stage 1 -> Stage 2):**
     - Stage 0 (`Flat vs Active`): exact 20,000-bin calibrated log-odds (`[-45, +45]`) ROC-AUC,
       PR-AUC, early `t_cut < 15 d` ROC-AUC, and Active Recall at fixed `Flat` FPR (`1%`, `0.1%`,
       `0.01%`) with zero float64 `1 - p_0` saturation!
     - Stage 1 (`Super-Class | Active`): 4-way routing (`Microlensing`, `Dippers`, `Periodic`, `Outbursts`).
     - Stage 2 (`Fine Class | Super-Class`): intra-superclass Macro-F1 (`PSPL/FFP/NonPSPL`, `Transit/EB`,
       `Pulsator/LPV`, `Eruptive/Flare`) + dedicated **Detectable Diluted BEB (`tc=EB, lab=EB, f_s<0.25`)
       vs Transit** ROC/PR-AUC in calibrated log-odds (`z_4 - z_5`).
     - **Cascade vs. Flat Argmax comparison** across Stage-0 gate thresholds `tau_0 in {0.30, 0.50, 0.70, 0.90}`.
  3. **Strict Probability Calibration, Proper Scoring Rules & Bulge Sky-Prior Shift:**
     - Exact Multi-Class Brier Score, exact unclipped Log-Loss (NLL from `z_cal`), Global ECE, MCE,
       and Per-Class One-vs-Rest ECE (`classwise_ece`) across all 10 classes.
     - Exact Bayes Roman Galactic Bulge Sky-Prior Shift (`96% Flat` realistic sky prior) using
       empirical calibration source priors + exact post-merge row-renormalization to `ROMAN_SKY_PRIOR`!
  4. **Uncertainty Quantification, Selective Abstention (Risk-Coverage / AURC) & Conformal Pairs:**
     - Exact analytical Risk-Coverage curve & AURC in calibrated logit-margin space (`[-5, +45]`,
       4,000 bins — zero `[0.999, 1.0]` saturation collapse!).
     - 95% Mondrian Split Conformal per-class coverage, singleton rate (`|S|==1`), empty rate, and
       10x10 co-occurrence matrix showing physical pairs in ambiguous `|S|==2` sets.
     - 128-D Mahalanobis OOD FPR95/FPR99 stability.
  5. **10^-4 - 10^-5 Tail False-Alarm Rates (with raw hit counts for exact binomial CIs) & Regime Slicing.**
  6. **Publication-Grade 6-Panel Diagnostic Figure (`stress_test_diagnostics.png`).**
"""
from __future__ import annotations

import argparse
import glob
import json
import math
from pathlib import Path
import sys
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.v2.calibrate import MahalanobisOODParams, TempBiasCalibration, _softmax_np
from pipeline.v2.classes_v2 import CLASS_NAMES_V2, N_CLASSES_V2
from pipeline.v2.model_v2 import BinMLv6, ModelConfigV6

TAIL_THRESHOLDS: Tuple[float, ...] = (0.50, 0.80, 0.90, 0.95, 0.99)
CASCADE_GATE_THRS: Tuple[float, ...] = (0.30, 0.50, 0.70, 0.90)
TCUT_BINS: List[Tuple[str, float, float]] = [
    ("06-12d", 0.0, 12.0),
    ("12-24d", 12.0, 24.0),
    ("24-40d", 24.0, 40.0),
    ("40-60d", 40.0, 60.0),
    ("60-72d", 60.0, 73.0),
]
MBASE_BINS: List[Tuple[str, float, float]] = [
    ("17.5-19.5", 0.0, 19.5),
    ("19.5-21.5", 19.5, 21.5),
    ("21.5-23.5", 21.5, 23.5),
    ("23.5-26.5", 23.5, 99.0),
]
FS_BINS: List[Tuple[str, float, float]] = [
    ("fs<0.25", 0.0, 0.25),
    ("0.25-0.60", 0.25, 0.60),
    ("fs>=0.60", 0.60, 2.0),
]
BAND_NAMES: Tuple[str, ...] = ("F146-only", "F146+1col", "All-3-bands")
SC_NAMES: Tuple[str, ...] = ("Flat", "Microlensing", "Dippers", "Periodic", "Outbursts")
SC_MAP = np.array([0, 1, 1, 1, 2, 2, 3, 3, 4, 4], dtype=np.int64)
SC_MEMBERS: Dict[str, List[int]] = {
    "Microlensing": [1, 2, 3],
    "Dippers": [4, 5],
    "Periodic": [6, 7],
    "Outbursts": [8, 9],
}

# Realistic Galactic Bulge sky priors for Bayes prior-shift alert-purity audit (~96% quiescent!)
ROMAN_SKY_PRIOR = np.array(
    [0.9600, 0.0005, 0.00005, 0.0001, 0.0020, 0.0060, 0.0150, 0.0140, 0.00085, 0.0015],
    dtype=np.float64,
)
ROMAN_SKY_PRIOR /= ROMAN_SKY_PRIOR.sum()

_N_ROC_BINS = 20000
_ROC_LOGIT_MIN = -45.0
_ROC_LOGIT_MAX = 45.0
_N_ECE_BINS = 15
_N_RC_BINS = 4000
_RC_LOGIT_MIN = -5.0
_RC_LOGIT_MAX = 45.0


def _logsumexp(a: np.ndarray, axis: int = 1) -> np.ndarray:
    m = np.max(a, axis=axis, keepdims=True)
    m_safe = np.where(np.isfinite(m), m, 0.0)
    s = np.sum(np.exp(a - m_safe), axis=axis)
    m_sq = np.squeeze(m, axis=axis)
    return np.where(np.isfinite(m_sq), m_sq + np.log(np.maximum(s, 1e-300)), -np.inf)


def fit_ensemble_temperature(log_p_ens: np.ndarray, labels: np.ndarray) -> float:
    """Fit 1-parameter scalar post-ensemble temperature ``T_ens > 0`` minimizing exact NLL on Val-Select."""
    from scipy.optimize import minimize_scalar

    z = np.asarray(log_p_ens, dtype=np.float64)
    y = np.asarray(labels, dtype=np.int64)
    rows = np.arange(y.size)
    if y.size == 0:
        return 1.0

    def _nll(log_t: float) -> float:
        t = math.exp(log_t)
        zt = z / t
        return float(np.mean(_logsumexp(zt, axis=1) - zt[rows, y]))

    res = minimize_scalar(_nll, bounds=(math.log(0.1), math.log(3.0)), method="bounded")
    return float(math.exp(float(res.x)))


def _bin_scalar(x: np.ndarray, lo: float, hi: float, n_bins: int) -> np.ndarray:
    xc = np.clip(x, lo, hi)
    return np.clip(np.floor((xc - lo) / (hi - lo) * n_bins).astype(np.int64), 0, n_bins - 1)


def _resolve_source_prior(blob: Dict[str, Any]) -> Tuple[np.ndarray, str]:
    """Extract empirical calibration-distribution class prior ``pi_src`` for exact Bayes sky-shift."""
    meta = blob.get("metadata", {})
    for key in ("val_select_class_counts", "train_class_counts"):
        raw = meta.get(key)
        if raw is not None and len(raw) == N_CLASSES_V2:
            arr = np.asarray(raw, dtype=np.float64)
            if np.all(arr > 0):
                return arr / arr.sum(), key
    pct = blob.get("per_class_test")
    if isinstance(pct, dict) and all(c in pct for c in CLASS_NAMES_V2):
        arr = np.asarray([float(pct[c]["support"]) for c in CLASS_NAMES_V2], dtype=np.float64)
        if np.all(arr > 0):
            return arr / arr.sum(), "per_class_test_support"
    return np.full(N_CLASSES_V2, 1.0 / N_CLASSES_V2, dtype=np.float64), "uniform_fallback"


def load_v2_checkpoint(
    ckpt_path: str, device: torch.device
) -> Tuple[BinMLv6, TempBiasCalibration, MahalanobisOODParams, np.ndarray, Dict[str, Any]]:
    blob = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    cfg = ModelConfigV6(**blob["config"])
    model = BinMLv6(cfg).to(device)
    model.load_state_dict(blob["model"], strict=True)
    model.eval()

    cal_d = blob["calibration"]
    cal = TempBiasCalibration(
        temperature=float(cal_d["temperature"]),
        prior_bias=np.asarray(cal_d["prior_bias"], dtype=np.float64),
        nll_before=float(cal_d.get("nll_before", 0.0)),
        nll_after=float(cal_d.get("nll_after", 0.0)),
        ece_before=float(cal_d.get("ece_before", 0.0)),
        ece_after=float(cal_d.get("ece_after", 0.0)),
        normalize_logits=bool(cal_d.get("normalize_logits", cfg.use_logit_norm)),
    )
    md = blob["mahalanobis_ood"]
    maha = MahalanobisOODParams(
        class_means=np.asarray(md["class_means"], dtype=np.float64),
        precision=np.asarray(md["precision"], dtype=np.float64),
        threshold_95=float(md["threshold_95"]),
        threshold_99=float(md["threshold_99"]),
    )
    conf_q95 = np.asarray(blob["conformal_q95"], dtype=np.float64)
    meta = dict(blob.get("metadata", {}))
    src_prior, src_origin = _resolve_source_prior(blob)
    meta["_src_prior"] = src_prior.tolist()
    meta["_src_prior_origin"] = src_origin
    return model, cal, maha, conf_q95, meta


def empty_accumulator() -> Dict[str, Any]:
    """Create a zero-initialized exact additive statistics dictionary (exact under merge!)."""
    return {
        "n_shards": 0,
        "n_events": 0,
        "cm_raw": np.zeros((N_CLASSES_V2, N_CLASSES_V2), dtype=np.int64),
        "cm_invw": np.zeros((N_CLASSES_V2, N_CLASSES_V2), dtype=np.float64),
        "cm_sky_counts": np.zeros((N_CLASSES_V2, N_CLASSES_V2), dtype=np.int64),
        "true_x_pred": np.zeros((N_CLASSES_V2, N_CLASSES_V2), dtype=np.int64),
        # Cascade matrices
        "sc_cm": np.zeros((5, 5), dtype=np.int64),
        "sc_active_cm": np.zeros((4, 4), dtype=np.int64),
        "stage2_cm": {name: np.zeros((len(idxs), len(idxs)), dtype=np.int64) for name, idxs in SC_MEMBERS.items()},
        "cascade_cm": {f"tau0={t:.2f}": np.zeros((N_CLASSES_V2, N_CLASSES_V2), dtype=np.int64) for t in CASCADE_GATE_THRS},
        # Proper scoring rules & classwise calibration
        "brier_sum": 0.0,
        "nll_sum": 0.0,
        "ece_cnt": np.zeros(_N_ECE_BINS, dtype=np.int64),
        "ece_conf_sum": np.zeros(_N_ECE_BINS, dtype=np.float64),
        "ece_acc_sum": np.zeros(_N_ECE_BINS, dtype=np.float64),
        "cw_ece_cnt": np.zeros((N_CLASSES_V2, _N_ECE_BINS), dtype=np.int64),
        "cw_ece_prob_sum": np.zeros((N_CLASSES_V2, _N_ECE_BINS), dtype=np.float64),
        "cw_ece_pos_sum": np.zeros((N_CLASSES_V2, _N_ECE_BINS), dtype=np.float64),
        # Selective classification (Risk-Coverage / AURC in calibrated logit-margin space)
        "rc_cnt": np.zeros(_N_RC_BINS, dtype=np.int64),
        "rc_err": np.zeros(_N_RC_BINS, dtype=np.int64),
        # Conformal & OOD
        "conf_n": np.zeros(N_CLASSES_V2, dtype=np.int64),
        "conf_cov": np.zeros(N_CLASSES_V2, dtype=np.int64),
        "conf_sz_sum": np.zeros(N_CLASSES_V2, dtype=np.int64),
        "conf_singleton": np.zeros(N_CLASSES_V2, dtype=np.int64),
        "conf_empty": 0,
        "conf_pair2": np.zeros((N_CLASSES_V2, N_CLASSES_V2), dtype=np.int64),
        "maha_gt95": 0,
        "maha_gt99": 0,
        # Epistemic ensemble disagreement (Jensen-Shannon divergence in nats; 0 for single model)
        "jsd_sum": 0.0,
        "jsd_correct_sum": 0.0,
        "jsd_error_sum": 0.0,
        "n_correct": 0,
        "n_error": 0,
        # 20,000-bin calibrated log-odds ROC/PR histograms ([-45, +45], zero saturation!)
        "roc_pos": np.zeros(_N_ROC_BINS, dtype=np.int64),
        "roc_neg": np.zeros(_N_ROC_BINS, dtype=np.int64),
        "roc_early_pos": np.zeros(_N_ROC_BINS, dtype=np.int64),
        "roc_early_neg": np.zeros(_N_ROC_BINS, dtype=np.int64),
        "roc_beb_pos": np.zeros(_N_ROC_BINS, dtype=np.int64),  # Transit (lab==4) vs Detectable Diluted BEB (tc==5, lab==5, fs<0.25)
        "roc_beb_neg": np.zeros(_N_ROC_BINS, dtype=np.int64),
        "tail_denoms": {
            "flat": 0,
            "true_pspl": 0,
            "diluted_beb_active": 0,
            "diluted_beb_all": 0,
            "transit": 0,
        },
        "tail_hits": {
            k: np.zeros(len(TAIL_THRESHOLDS), dtype=np.int64)
            for k in (
                "flat_to_nonpspl",
                "flat_to_ffp",
                "flat_to_transit",
                "flat_to_flare",
                "flat_to_active",
                "true_pspl_to_nonpspl",
                "diluted_beb_active_to_transit",
                "diluted_beb_all_to_transit",
                "transit_recall",
                "transit_active_recall",
            )
        },
        "by_tcut": {name: np.zeros((N_CLASSES_V2, N_CLASSES_V2), dtype=np.int64) for name, _, _ in TCUT_BINS},
        "by_mbase": {name: np.zeros((N_CLASSES_V2, N_CLASSES_V2), dtype=np.int64) for name, _, _ in MBASE_BINS},
        "by_fs": {name: np.zeros((N_CLASSES_V2, N_CLASSES_V2), dtype=np.int64) for name, _, _ in FS_BINS},
        "by_bands": {name: np.zeros((N_CLASSES_V2, N_CLASSES_V2), dtype=np.int64) for name in BAND_NAMES},
        "src_prior": None,
        "src_prior_origin": "",
    }


def merge_accumulators(accs: Sequence[Dict[str, Any]]) -> Dict[str, Any]:
    """Exactly sum additive statistics across any number of parallel workers / shards."""
    out = empty_accumulator()
    arr_keys = (
        "cm_raw", "cm_invw", "cm_sky_counts", "true_x_pred", "sc_cm", "sc_active_cm",
        "ece_cnt", "ece_conf_sum", "ece_acc_sum",
        "cw_ece_cnt", "cw_ece_prob_sum", "cw_ece_pos_sum",
        "rc_cnt", "rc_err",
        "conf_n", "conf_cov", "conf_sz_sum", "conf_singleton", "conf_pair2",
        "roc_pos", "roc_neg", "roc_early_pos", "roc_early_neg", "roc_beb_pos", "roc_beb_neg",
    )
    for a in accs:
        out["n_shards"] += int(a["n_shards"])
        out["n_events"] += int(a["n_events"])
        out["brier_sum"] += float(a["brier_sum"])
        out["nll_sum"] += float(a["nll_sum"])
        out["conf_empty"] += int(a["conf_empty"])
        out["maha_gt95"] += int(a["maha_gt95"])
        out["maha_gt99"] += int(a["maha_gt99"])
        out["jsd_sum"] += float(a.get("jsd_sum", 0.0))
        out["jsd_correct_sum"] += float(a.get("jsd_correct_sum", 0.0))
        out["jsd_error_sum"] += float(a.get("jsd_error_sum", 0.0))
        out["n_correct"] += int(a.get("n_correct", 0))
        out["n_error"] += int(a.get("n_error", 0))
        if out["src_prior"] is None and a.get("src_prior") is not None:
            out["src_prior"] = list(a["src_prior"])
            out["src_prior_origin"] = str(a.get("src_prior_origin", ""))
        for k in arr_keys:
            out[k] = out[k] + a[k]
        for k in out["tail_denoms"]:
            out["tail_denoms"][k] += int(a["tail_denoms"][k])
        for k in out["tail_hits"]:
            out["tail_hits"][k] = out["tail_hits"][k] + a["tail_hits"][k]
        for grp in ("stage2_cm", "cascade_cm", "by_tcut", "by_mbase", "by_fs", "by_bands"):
            for k in out[grp]:
                out[grp][k] = out[grp][k] + a[grp][k]
    return out


def _infer_member(
    model: BinMLv6,
    cal: TempBiasCalibration,
    maha: MahalanobisOODParams,
    f146: np.ndarray,
    f087: np.ndarray,
    f213: np.ndarray,
    pres: np.ndarray,
    device: torch.device,
    batch_size: int,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Run one calibrated model on shard arrays and return ``(z_cal, maha_dist, maha_gt95, maha_gt99)``."""
    n = pres.shape[0]
    amp_enabled = device.type == "cuda" and torch.cuda.is_bf16_supported()
    in_dtype = torch.bfloat16 if amp_enabled else torch.float32
    nb = device.type == "cuda"

    lgs_list, pls_list = [], []
    with torch.inference_mode():
        for i in range(0, n, batch_size):
            j = min(n, i + batch_size)
            feats = {
                "F146": torch.from_numpy(f146[i:j]).to(device, dtype=in_dtype, non_blocking=nb),
                "F087": torch.from_numpy(f087[i:j]).to(device, dtype=in_dtype, non_blocking=nb),
                "F213": torch.from_numpy(f213[i:j]).to(device, dtype=in_dtype, non_blocking=nb),
            }
            pr = torch.from_numpy(pres[i:j]).to(device, non_blocking=nb)
            pmap = {"F146": pr[:, 0], "F087": pr[:, 1], "F213": pr[:, 2]}
            if amp_enabled:
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg, pl = model(feats, pmap, return_pooled=True)
            else:
                lg, pl = model(feats, pmap, return_pooled=True)
            lgs_list.append(lg.float().cpu().numpy())
            pls_list.append(pl.float().cpu().numpy())

    z_cal = cal.apply_logits(np.concatenate(lgs_list, axis=0))
    pooled = np.concatenate(pls_list, axis=0)
    md = maha.score(pooled)
    return z_cal, md, (md > maha.threshold_95), (md > maha.threshold_99)


def _fold_predictions_into_acc(
    acc: Dict[str, Any],
    z_cal: np.ndarray,
    probs: np.ndarray,
    maha_gt95_mask: np.ndarray,
    maha_gt99_mask: np.ndarray,
    conf_q95: np.ndarray,
    shard: Dict[str, np.ndarray],
    src_prior: Optional[Sequence[float]] = None,
    src_prior_origin: str = "",
    jsd: Optional[np.ndarray] = None,
) -> None:
    """Fold exact calibrated log-probs ``z_cal`` and ``probs`` into ``acc`` (shared by 1-model & ensemble!)."""
    pres = np.ascontiguousarray(shard["present"], dtype=np.bool_)
    lab = np.ascontiguousarray(shard["label"], dtype=np.int64)
    tc = np.ascontiguousarray(shard["true_class"], dtype=np.int64) if "true_class" in shard else lab
    mb = np.ascontiguousarray(shard["m_base"], dtype=np.float32) if "m_base" in shard else np.full(lab.size, 21.0, dtype=np.float32)
    fs = np.ascontiguousarray(shard["f_s_ref"], dtype=np.float32) if "f_s_ref" in shard else np.ones(lab.size, dtype=np.float32)
    tcut = np.ascontiguousarray(shard["t_cut"], dtype=np.float32) if "t_cut" in shard else np.full(lab.size, 72.0, dtype=np.float32)
    kp = np.maximum(np.ascontiguousarray(shard["keep_prob"], dtype=np.float64), 1e-6) if "keep_prob" in shard else np.ones(lab.size, dtype=np.float64)

    n = lab.size
    if n == 0:
        return
    rows = np.arange(n)

    if src_prior is not None:
        sp = np.asarray(src_prior, dtype=np.float64)
        sp = sp / max(float(sp.sum()), 1e-12)
        sp_origin = src_prior_origin or "explicit"
    else:
        sp = np.full(N_CLASSES_V2, 1.0 / N_CLASSES_V2, dtype=np.float64)
        sp_origin = "uniform_default"
    if acc.get("src_prior") is None:
        acc["src_prior"] = sp.tolist()
        acc["src_prior_origin"] = sp_origin

    preds = z_cal.argmax(axis=1)
    w = 1.0 / kp
    is_corr = preds == lab
    acc["n_correct"] += int(is_corr.sum())
    acc["n_error"] += int((~is_corr).sum())
    if jsd is not None:
        acc["jsd_sum"] += float(np.sum(jsd))
        if np.any(is_corr):
            acc["jsd_correct_sum"] += float(np.sum(jsd[is_corr]))
        if np.any(~is_corr):
            acc["jsd_error_sum"] += float(np.sum(jsd[~is_corr]))

    acc["n_shards"] += 1
    acc["n_events"] += int(n)
    np.add.at(acc["cm_raw"], (lab, preds), 1)
    np.add.at(acc["cm_invw"], (lab, preds), w)
    np.add.at(acc["true_x_pred"], (tc, preds), 1)

    # Exact Bayes Roman Galactic Bulge Sky-Prior Shift (~96% quiescent Flat sky prior!)
    # Shift calibrated logits directly (no 1e-12 log-clip); store raw counts & row-renormalize in summarize()
    sky_log_shift = np.log(ROMAN_SKY_PRIOR / np.maximum(sp, 1e-12))
    preds_sky = (z_cal + sky_log_shift[None, :]).argmax(axis=1)
    np.add.at(acc["cm_sky_counts"], (lab, preds_sky), 1)

    # Proper Scoring Rules: Exact Multi-Class Brier Score & Exact Unclipped Log-Loss (NLL)
    p_true = probs[rows, lab]
    acc["brier_sum"] += float(np.sum(np.sum(probs * probs, axis=1) - 2.0 * p_true + 1.0))
    lse_all = _logsumexp(z_cal, axis=1)
    acc["nll_sum"] += float(np.sum(lse_all - z_cal[rows, lab]))

    # Level-1 5 Super-Classes & Hierarchical Cascade Evaluation
    sc_probs = np.column_stack([
        probs[:, 0],
        probs[:, 1] + probs[:, 2] + probs[:, 3],
        probs[:, 4] + probs[:, 5],
        probs[:, 6] + probs[:, 7],
        probs[:, 8] + probs[:, 9],
    ])
    sc_true = SC_MAP[lab]
    np.add.at(acc["sc_cm"], (sc_true, sc_probs.argmax(axis=1)), 1)

    # Stage 1: Active-only 4-way Super-Class routing (given truly Active)
    m_act = lab != 0
    if np.any(m_act):
        sc_act_pred = sc_probs[m_act, 1:].argmax(axis=1)
        np.add.at(acc["sc_active_cm"], (sc_true[m_act] - 1, sc_act_pred), 1)

    # Stage 2: Intra-SuperClass fine discrimination (given true SuperClass)
    for sc_idx, (sc_name, members) in enumerate(SC_MEMBERS.items(), start=1):
        m_sc = sc_true == sc_idx
        if np.any(m_sc):
            sub_z = z_cal[m_sc][:, members]
            sub_pred = sub_z.argmax(axis=1)
            sub_true = np.array([members.index(int(y)) for y in lab[m_sc]], dtype=np.int64)
            np.add.at(acc["stage2_cm"][sc_name], (sub_true, sub_pred), 1)

    # Cascade Decision Rule: Gate P(Active) >= tau_0 -> Best Active SuperClass -> Best Fine Class in SuperClass
    p_act = 1.0 - probs[:, 0]
    best_act_sc = sc_probs[:, 1:].argmax(axis=1) + 1  # in {1..4}
    fine_within_sc = np.zeros(n, dtype=np.int64)
    for sc_idx, (_, members) in enumerate(SC_MEMBERS.items(), start=1):
        ms = best_act_sc == sc_idx
        if np.any(ms):
            local_best = z_cal[ms][:, members].argmax(axis=1)
            fine_within_sc[ms] = np.asarray(members, dtype=np.int64)[local_best]
    for thr in CASCADE_GATE_THRS:
        c_pred = np.where(p_act < thr, 0, fine_within_sc)
        np.add.at(acc["cascade_cm"][f"tau0={thr:.2f}"], (lab, c_pred), 1)

    # Global & Classwise 15-bin ECE sufficient stats
    conf = probs[rows, preds]
    corr = (preds == lab).astype(np.float64)
    eb = np.clip(np.floor(conf * _N_ECE_BINS).astype(np.int64), 0, _N_ECE_BINS - 1)
    np.add.at(acc["ece_cnt"], eb, 1)
    np.add.at(acc["ece_conf_sum"], eb, conf)
    np.add.at(acc["ece_acc_sum"], eb, corr)
    for c in range(N_CLASSES_V2):
        pc = probs[:, c]
        ebc = np.clip(np.floor(pc * _N_ECE_BINS).astype(np.int64), 0, _N_ECE_BINS - 1)
        np.add.at(acc["cw_ece_cnt"][c], ebc, 1)
        np.add.at(acc["cw_ece_prob_sum"][c], ebc, pc)
        np.add.at(acc["cw_ece_pos_sum"][c], ebc, (lab == c).astype(np.float64))

    # Selective Classification Risk-Coverage histogram in calibrated logit-margin space ([-5, +45], 4000 bins)
    z_other = z_cal.copy()
    z_other[rows, preds] = -np.inf
    conf_logit = z_cal[rows, preds] - _logsumexp(z_other, axis=1)
    rcb = _bin_scalar(conf_logit, _RC_LOGIT_MIN, _RC_LOGIT_MAX, _N_RC_BINS)
    np.add.at(acc["rc_cnt"], rcb, 1)
    np.add.at(acc["rc_err"], rcb, (preds != lab).astype(np.int64))

    # Mondrian 95% Conformal coverage, singleton rate & pairwise co-occurrence in |S|==2 sets
    inc = (1.0 - probs) <= conf_q95[None, :]
    set_sz = inc.sum(axis=1)
    covered = inc[rows, lab]
    acc["conf_empty"] += int((set_sz == 0).sum())
    for c in range(N_CLASSES_V2):
        mc = lab == c
        if np.any(mc):
            acc["conf_n"][c] += int(mc.sum())
            acc["conf_cov"][c] += int(covered[mc].sum())
            acc["conf_sz_sum"][c] += int(set_sz[mc].sum())
            acc["conf_singleton"][c] += int((set_sz[mc] == 1).sum())
    m_pair = set_sz == 2
    if np.any(m_pair):
        inc2 = inc[m_pair].astype(np.int64)
        co = inc2.T @ inc2
        np.fill_diagonal(co, 0)
        acc["conf_pair2"] = acc["conf_pair2"] + co

    # 128-D Mahalanobis OOD
    acc["maha_gt95"] += int(np.sum(maha_gt95_mask))
    acc["maha_gt99"] += int(np.sum(maha_gt99_mask))

    # 20,000-bin exact calibrated log-odds ROC/PR histograms (zero 1-p_0 / 1e-12 saturation!)
    l_act = _logsumexp(z_cal[:, 1:], axis=1) - z_cal[:, 0]
    rb = _bin_scalar(l_act, _ROC_LOGIT_MIN, _ROC_LOGIT_MAX, _N_ROC_BINS)
    y_act = lab != 0
    np.add.at(acc["roc_pos"], rb[y_act], 1)
    np.add.at(acc["roc_neg"], rb[~y_act], 1)
    m_early = tcut < 15.0
    if np.any(m_early):
        np.add.at(acc["roc_early_pos"], rb[m_early & y_act], 1)
        np.add.at(acc["roc_early_neg"], rb[m_early & (~y_act)], 1)

    m_tr = lab == 4
    m_dbeb_act = (tc == 5) & (lab == 5) & (fs < 0.25)
    m_dbeb_all = (tc == 5) & (fs < 0.25)
    l_tr_vs_eb = z_cal[:, 4] - z_cal[:, 5]
    if np.any(m_tr):
        np.add.at(acc["roc_beb_pos"], _bin_scalar(l_tr_vs_eb[m_tr], _ROC_LOGIT_MIN, _ROC_LOGIT_MAX, _N_ROC_BINS), 1)
    if np.any(m_dbeb_act):
        np.add.at(acc["roc_beb_neg"], _bin_scalar(l_tr_vs_eb[m_dbeb_act], _ROC_LOGIT_MIN, _ROC_LOGIT_MAX, _N_ROC_BINS), 1)

    # 10^-4 - 10^-5 Tail False-Alarm & Recall Rates
    m_flat = lab == 0
    m_tpspl = (tc == 1) & (lab == 1)
    acc["tail_denoms"]["flat"] += int(m_flat.sum())
    acc["tail_denoms"]["true_pspl"] += int(m_tpspl.sum())
    acc["tail_denoms"]["diluted_beb_active"] += int(m_dbeb_act.sum())
    acc["tail_denoms"]["diluted_beb_all"] += int(m_dbeb_all.sum())
    acc["tail_denoms"]["transit"] += int(m_tr.sum())

    for ti, thr in enumerate(TAIL_THRESHOLDS):
        if np.any(m_flat):
            acc["tail_hits"]["flat_to_nonpspl"][ti] += int((probs[m_flat, 3] >= thr).sum())
            acc["tail_hits"]["flat_to_ffp"][ti] += int((probs[m_flat, 2] >= thr).sum())
            acc["tail_hits"]["flat_to_transit"][ti] += int((probs[m_flat, 4] >= thr).sum())
            acc["tail_hits"]["flat_to_flare"][ti] += int((probs[m_flat, 9] >= thr).sum())
            acc["tail_hits"]["flat_to_active"][ti] += int((p_act[m_flat] >= thr).sum())
        if np.any(m_tpspl):
            acc["tail_hits"]["true_pspl_to_nonpspl"][ti] += int((probs[m_tpspl, 3] >= thr).sum())
        if np.any(m_dbeb_act):
            acc["tail_hits"]["diluted_beb_active_to_transit"][ti] += int((probs[m_dbeb_act, 4] >= thr).sum())
        if np.any(m_dbeb_all):
            acc["tail_hits"]["diluted_beb_all_to_transit"][ti] += int((probs[m_dbeb_all, 4] >= thr).sum())
        if np.any(m_tr):
            acc["tail_hits"]["transit_recall"][ti] += int((probs[m_tr, 4] >= thr).sum())
            acc["tail_hits"]["transit_active_recall"][ti] += int((p_act[m_tr] >= thr).sum())

    # Regime slices
    for name, lo, hi in TCUT_BINS:
        m = (tcut >= lo) & (tcut < hi)
        if np.any(m):
            np.add.at(acc["by_tcut"][name], (lab[m], preds[m]), 1)
    for name, lo, hi in MBASE_BINS:
        m = (mb >= lo) & (mb < hi)
        if np.any(m):
            np.add.at(acc["by_mbase"][name], (lab[m], preds[m]), 1)
    for name, lo, hi in FS_BINS:
        m = (fs >= lo) & (fs < hi)
        if np.any(m):
            np.add.at(acc["by_fs"][name], (lab[m], preds[m]), 1)
    n_col = pres[:, 1].astype(np.int32) + pres[:, 2].astype(np.int32)
    for ci, bname in enumerate(BAND_NAMES):
        m = n_col == ci
        if np.any(m):
            np.add.at(acc["by_bands"][bname], (lab[m], preds[m]), 1)


def score_shard_into_acc(
    acc: Dict[str, Any],
    model: BinMLv6,
    cal: TempBiasCalibration,
    maha: MahalanobisOODParams,
    conf_q95: np.ndarray,
    shard: Dict[str, np.ndarray],
    device: torch.device,
    batch_size: int = 512,
    src_prior: Optional[Sequence[float]] = None,
    src_prior_origin: str = "",
) -> None:
    """Evaluate a single calibrated checkpoint on one shard and fold exact statistics into ``acc``."""
    f146 = np.ascontiguousarray(shard["F146"])
    f087 = np.ascontiguousarray(shard["F087"])
    f213 = np.ascontiguousarray(shard["F213"])
    pres = np.ascontiguousarray(shard["present"], dtype=np.bool_)
    if pres.shape[0] == 0:
        return
    z_cal, _, m95, m99 = _infer_member(model, cal, maha, f146, f087, f213, pres, device, batch_size)
    probs = _softmax_np(z_cal)
    _fold_predictions_into_acc(
        acc, z_cal, probs, m95, m99, conf_q95, shard,
        src_prior=src_prior, src_prior_origin=src_prior_origin, jsd=None,
    )


def score_shard_ensemble_into_acc(
    acc: Dict[str, Any],
    members: Sequence[Tuple[BinMLv6, TempBiasCalibration, MahalanobisOODParams]],
    conf_q95: np.ndarray,
    shard: Dict[str, np.ndarray],
    device: torch.device,
    batch_size: int = 512,
    src_prior: Optional[Sequence[float]] = None,
    src_prior_origin: str = "",
    ens_temperature: float = 1.0,
    ens_maha_thresholds: Optional[Tuple[float, float]] = None,
) -> None:
    """Evaluate an M-seed calibrated ensemble via exact zero-underflow log-mixture, post-ensemble T_ens,
    continuous standardized Mahalanobis OOD thresholds, and epistemic JSD."""
    if not members:
        raise ValueError("Ensemble requires at least 1 member")
    if ens_temperature <= 0.0 or not math.isfinite(ens_temperature):
        raise ValueError(f"ens_temperature must be positive and finite, got {ens_temperature}")
    f146 = np.ascontiguousarray(shard["F146"])
    f087 = np.ascontiguousarray(shard["F087"])
    f213 = np.ascontiguousarray(shard["F213"])
    pres = np.ascontiguousarray(shard["present"], dtype=np.bool_)
    if pres.shape[0] == 0:
        return

    log_p_list, md_norm_list, m95_list, m99_list = [], [], [], []
    for model, cal, maha in members:
        z_m, md_m, m95_m, m99_m = _infer_member(model, cal, maha, f146, f087, f213, pres, device, batch_size)
        log_p_m = z_m - _logsumexp(z_m, axis=1)[:, None]
        log_p_list.append(log_p_m)
        md_norm_list.append(md_m / max(float(maha.threshold_95), 1e-12))
        m95_list.append(m95_m)
        m99_list.append(m99_m)

    m_cnt = len(members)
    log_p_stack = np.stack(log_p_list, axis=0)  # (M, N, K)
    log_p_mix = _logsumexp(log_p_stack, axis=0) - math.log(m_cnt)  # exact log(mean(p_m)), zero underflow!
    probs_mix = _softmax_np(log_p_mix)

    # Epistemic JSD measures true member disagreement prior to scalar post-ensemble sharpening
    if m_cnt > 1:
        p_stack = np.exp(log_p_stack)
        h_ens = -np.sum(np.where(probs_mix > 0.0, probs_mix * log_p_mix, 0.0), axis=1)
        h_mem = -np.sum(np.where(p_stack > 0.0, p_stack * log_p_stack, 0.0), axis=2)
        jsd: Optional[np.ndarray] = np.maximum(h_ens - np.mean(h_mem, axis=0), 0.0)
    else:
        jsd = None

    # Apply post-ensemble scalar temperature T_ens (fit on Val-Select) to eliminate Jensen underconfidence!
    z_cal_ens = log_p_mix / float(ens_temperature) if abs(ens_temperature - 1.0) > 1e-12 else log_p_mix
    probs_ens = _softmax_np(z_cal_ens)

    if ens_maha_thresholds is not None and m_cnt > 1:
        md_ens = np.mean(md_norm_list, axis=0)
        m95 = md_ens > float(ens_maha_thresholds[0])
        m99 = md_ens > float(ens_maha_thresholds[1])
    else:
        m95 = np.mean(m95_list, axis=0) >= 0.5
        m99 = np.mean(m99_list, axis=0) >= 0.5

    _fold_predictions_into_acc(
        acc, z_cal_ens, probs_ens, m95, m99, conf_q95, shard,
        src_prior=src_prior, src_prior_origin=src_prior_origin, jsd=jsd,
    )


def _metrics_from_cm(cm: np.ndarray, names: Sequence[str] = CLASS_NAMES_V2) -> Dict[str, Any]:
    tot = float(cm.sum())
    acc = float(np.trace(cm) / max(tot, 1e-12))
    per_c = {}
    f1s = []
    for c, cname in enumerate(names):
        tp = float(cm[c, c])
        sup = float(cm[c, :].sum())
        pred_c = float(cm[:, c].sum())
        pr = tp / max(pred_c, 1e-12)
        rc = tp / max(sup, 1e-12)
        f1 = 2.0 * pr * rc / max(pr + rc, 1e-12)
        per_c[cname] = {"support": round(sup, 1), "precision": round(pr, 4), "recall": round(rc, 4), "f1": round(f1, 4)}
        if sup > 0:
            f1s.append(f1)
    return {
        "n": round(tot, 1),
        "accuracy": round(acc, 4),
        "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 4),
        "per_class": per_c,
    }


def _roc_pr_from_hist(pos_h: np.ndarray, neg_h: np.ndarray) -> Tuple[float, float, Dict[str, float]]:
    n_pos = float(pos_h.sum())
    n_neg = float(neg_h.sum())
    if n_pos <= 0 or n_neg <= 0:
        return 0.0, 0.0, {}
    pos_r = pos_h[::-1].astype(np.float64)
    neg_r = neg_h[::-1].astype(np.float64)
    nz = np.flatnonzero((pos_r + neg_r) > 0.0)
    pr_nz = pos_r[nz]
    nr_nz = neg_r[nz]
    tp = np.cumsum(pr_nz)
    fp = np.cumsum(nr_nz)
    tpr = np.r_[0.0, tp / n_pos]
    fpr = np.r_[0.0, fp / n_neg]
    roc = float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))
    prec = tp / np.maximum(tp + fp, 1.0)
    pr = float(np.sum(prec * pr_nz) / n_pos)
    rec_at_fpr = {}
    for target_fpr in (0.01, 0.001, 0.0001):
        valid = np.flatnonzero(fpr <= target_fpr)
        rec_at_fpr[f"fpr<={target_fpr:g}"] = round(float(tpr[valid[-1]]) if valid.size else 0.0, 4)
    return round(roc, 5), round(pr, 5), rec_at_fpr


def _risk_coverage_from_hist(rc_cnt: np.ndarray, rc_err: np.ndarray) -> Dict[str, Any]:
    """Exact analytical AURC and interpolated accuracy-at-coverage from logit-margin histograms."""
    tot = float(rc_cnt.sum())
    if tot <= 0.0:
        return {"aurc": 0.0, "acc_at_coverage": {}}
    cnt_rev = rc_cnt[::-1].astype(np.float64)
    err_rev = rc_err[::-1].astype(np.float64)
    nz = np.flatnonzero(cnt_rev > 0.0)
    m = cnt_rev[nz]
    e = err_rev[nz]
    r = e / m
    n1 = np.cumsum(m)
    e1 = np.cumsum(e)
    n0 = n1 - m
    e0 = e1 - e
    # Analytical integral over [n0, n0+m] of (e0 + r*t)/(n0 + t) dt
    log_ratio = np.log(np.where(n0 > 0.0, n1 / np.maximum(n0, 1.0), 1.0))
    seg = np.where(n0 <= 0.0, e, r * m + (e0 - r * n0) * log_ratio)
    aurc = float(np.sum(seg) / tot)
    acc_at: Dict[str, float] = {}
    for target in (0.99, 0.95, 0.90, 0.80, 0.70):
        target_n = target * tot
        idx = int(np.searchsorted(n1, target_n, side="left"))
        if idx < m.size:
            need = max(0.0, target_n - n0[idx])
            risk_t = (e0[idx] + r[idx] * need) / max(target_n, 1e-12)
            acc_at[f"cov={int(round(target * 100))}%"] = round(float(1.0 - risk_t), 4)
    return {"aurc": round(aurc, 6), "acc_at_coverage": acc_at}


def summarize_accumulator(acc: Dict[str, Any]) -> Dict[str, Any]:
    n_tot = max(int(acc["n_events"]), 1)
    ece_cnt = acc["ece_cnt"]
    non_empty = ece_cnt > 0
    ece = float(np.sum(np.abs(acc["ece_acc_sum"][non_empty] - acc["ece_conf_sum"][non_empty])) / n_tot)
    mce = float(np.max(np.abs(acc["ece_acc_sum"][non_empty] - acc["ece_conf_sum"][non_empty]) / ece_cnt[non_empty])) if np.any(non_empty) else 0.0

    cw_ece_per_c: Dict[str, float] = {}
    for c, cname in enumerate(CLASS_NAMES_V2):
        ne = acc["cw_ece_cnt"][c] > 0
        if np.any(ne):
            cw_ece_per_c[cname] = round(
                float(np.sum(np.abs(acc["cw_ece_pos_sum"][c, ne] - acc["cw_ece_prob_sum"][c, ne])) / n_tot), 5
            )
    mean_cw_ece = round(float(np.mean(list(cw_ece_per_c.values()))) if cw_ece_per_c else 0.0, 5)

    # Exact post-merge row-renormalized Roman Galactic Bulge sky-prior confusion matrix
    sky_rows = acc["cm_sky_counts"].sum(axis=1, keepdims=True).astype(np.float64)
    cm_sky = np.where(
        sky_rows > 0.0,
        acc["cm_sky_counts"].astype(np.float64) * (n_tot * ROMAN_SKY_PRIOR[:, None] / np.maximum(sky_rows, 1.0)),
        0.0,
    )

    roc_all, pr_all, rec_fpr_all = _roc_pr_from_hist(acc["roc_pos"], acc["roc_neg"])
    roc_early, pr_early, _ = _roc_pr_from_hist(acc["roc_early_pos"], acc["roc_early_neg"])
    roc_beb, pr_beb, rec_fpr_beb = _roc_pr_from_hist(acc["roc_beb_pos"], acc["roc_beb_neg"])

    tail_rates: Dict[str, Dict[str, float]] = {}
    tail_hits_out: Dict[str, Dict[str, int]] = {}
    denom_map = {
        "flat_to_nonpspl": "flat",
        "flat_to_ffp": "flat",
        "flat_to_transit": "flat",
        "flat_to_flare": "flat",
        "flat_to_active": "flat",
        "true_pspl_to_nonpspl": "true_pspl",
        "diluted_beb_active_to_transit": "diluted_beb_active",
        "diluted_beb_all_to_transit": "diluted_beb_all",
        "transit_recall": "transit",
        "transit_active_recall": "transit",
    }
    for key, dk in denom_map.items():
        den = max(int(acc["tail_denoms"][dk]), 1)
        tail_rates[key] = {
            f"p>={thr:.2f}": round(float(acc["tail_hits"][key][ti]) / den, 7)
            for ti, thr in enumerate(TAIL_THRESHOLDS)
        }
        tail_hits_out[key] = {
            f"p>={thr:.2f}": int(acc["tail_hits"][key][ti])
            for ti, thr in enumerate(TAIL_THRESHOLDS)
        }

    conf_per_c = {
        CLASS_NAMES_V2[c]: round(float(acc["conf_cov"][c]) / max(int(acc["conf_n"][c]), 1), 4)
        for c in range(N_CLASSES_V2) if acc["conf_n"][c] > 0
    }
    singleton_rate = round(float(acc["conf_singleton"].sum()) / n_tot, 4)

    # Top ambiguous conformal size-2 pairs
    pairs: List[Tuple[int, str]] = []
    p2 = acc["conf_pair2"]
    for i in range(N_CLASSES_V2):
        for j in range(i + 1, N_CLASSES_V2):
            if p2[i, j] > 0:
                pairs.append((int(p2[i, j]), f"{CLASS_NAMES_V2[i]} + {CLASS_NAMES_V2[j]}"))
    pairs.sort(reverse=True)
    top_conf_pairs = [{"pair": nm, "count": cnt} for cnt, nm in pairs[:8]]

    stage2_summary = {
        sc_name: _metrics_from_cm(acc["stage2_cm"][sc_name], [CLASS_NAMES_V2[i] for i in idxs])
        for sc_name, idxs in SC_MEMBERS.items()
    }
    cascade_summary = {
        k: {
            "accuracy": m["accuracy"],
            "macro_f1": m["macro_f1"],
            "flat_f1": m["per_class"]["Flat"]["f1"],
            "pspl_f1": m["per_class"]["PSPL"]["f1"],
            "nonpspl_f1": m["per_class"]["NonPSPL"]["f1"],
            "transit_f1": m["per_class"]["Transit"]["f1"],
        }
        for k, v in acc["cascade_cm"].items()
        for m in [_metrics_from_cm(v)]
    }

    return {
        "n_shards": int(acc["n_shards"]),
        "n_events": int(acc["n_events"]),
        "sky_shift_src_prior_origin": str(acc.get("src_prior_origin", "")),
        "sky_shift_src_prior": [round(float(x), 6) for x in acc["src_prior"]] if acc.get("src_prior") is not None else None,
        "overall_unweighted": _metrics_from_cm(acc["cm_raw"]),
        "overall_inv_keep_prob_weighted": _metrics_from_cm(acc["cm_invw"]),
        "roman_bulge_sky_prior_96pct_flat": _metrics_from_cm(cm_sky),
        "cascade_evaluation": {
            "stage0_flat_vs_active": {
                "roc_auc": roc_all,
                "pr_auc": pr_all,
                "recall_at_fixed_flat_fpr": rec_fpr_all,
                "early_tcut_lt15d_roc_auc": roc_early,
                "early_tcut_lt15d_pr_auc": pr_early,
            },
            "stage1_superclass_all5": _metrics_from_cm(acc["sc_cm"], SC_NAMES),
            "stage1_superclass_given_active": _metrics_from_cm(acc["sc_active_cm"], SC_NAMES[1:]),
            "stage2_intra_superclass": stage2_summary,
            "stage2_transit_vs_diluted_beb_active_fs_lt_025": {
                "roc_auc": roc_beb,
                "pr_auc": pr_beb,
                "transit_recall_at_beb_fpr": rec_fpr_beb,
            },
            "cascade_vs_flat_argmax": cascade_summary,
        },
        "probability_and_uncertainty": {
            "brier_score": round(float(acc["brier_sum"]) / n_tot, 5),
            "nll_logloss": round(float(acc["nll_sum"]) / n_tot, 5),
            "ece": round(ece, 5),
            "mce": round(mce, 5),
            "mean_classwise_ece": mean_cw_ece,
            "classwise_ece": cw_ece_per_c,
            "selective_classification": _risk_coverage_from_hist(acc["rc_cnt"], acc["rc_err"]),
            "mondrian_95_coverage": round(float(acc["conf_cov"].sum()) / n_tot, 4),
            "mondrian_95_mean_set_size": round(float(acc["conf_sz_sum"].sum()) / n_tot, 3),
            "mondrian_95_singleton_rate": singleton_rate,
            "mondrian_95_empty_rate": round(float(acc["conf_empty"]) / n_tot, 6),
            "mondrian_95_per_class": conf_per_c,
            "mondrian_top_ambiguous_pairs": top_conf_pairs,
            "mahalanobis_fpr95": round(float(acc["maha_gt95"]) / n_tot, 4),
            "mahalanobis_fpr99": round(float(acc["maha_gt99"]) / n_tot, 4),
            "epistemic_jsd_mean": round(float(acc.get("jsd_sum", 0.0)) / n_tot, 6),
            "epistemic_jsd_correct": round(float(acc.get("jsd_correct_sum", 0.0)) / max(int(acc.get("n_correct", 0)), 1), 6),
            "epistemic_jsd_error": round(float(acc.get("jsd_error_sum", 0.0)) / max(int(acc.get("n_error", 0)), 1), 6),
        },
        "tail_denoms": {k: int(v) for k, v in acc["tail_denoms"].items()},
        "tail_hits": tail_hits_out,
        "tail_rates": tail_rates,
        "by_tcut": {k: _metrics_from_cm(v) for k, v in acc["by_tcut"].items()},
        "by_mbase": {k: _metrics_from_cm(v) for k, v in acc["by_mbase"].items()},
        "by_fs": {k: _metrics_from_cm(v) for k, v in acc["by_fs"].items()},
        "by_bands": {k: _metrics_from_cm(v) for k, v in acc["by_bands"].items()},
        "cm_raw": acc["cm_raw"].tolist(),
        "cm_invw": np.round(acc["cm_invw"], 2).tolist(),
        "cm_sky_counts": acc["cm_sky_counts"].tolist(),
        "true_x_pred": acc["true_x_pred"].tolist(),
    }


def save_stress_test_plot(summary: Dict[str, Any], out_png: Path) -> str:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    n_ev = summary["n_events"]
    fig, axes = plt.subplots(2, 3, figsize=(19.5, 11.2), dpi=150)
    fig.suptitle(f"BinML v2.2 — Out-of-Sample Stress Test, Cascade & Probability Audit (N = {n_ev:,} Unseen Events)", fontsize=14, fontweight="bold")

    # Panel 1: Streaming t_cut curve
    ax = axes[0, 0]
    xs = [k for k, _, _ in TCUT_BINS]
    tcut_vals = [summary["by_tcut"][k]["macro_f1"] for k in xs]
    ax.plot(xs, tcut_vals, "o-", lw=2.2, label="10-Class Macro-F1", color="#2563eb")
    for cls, col in [("PSPL", "#0ea5e9"), ("NonPSPL", "#ef4444"), ("Transit", "#f59e0b"), ("FFP", "#06b6d4")]:
        ys_c = [summary["by_tcut"][k]["per_class"][cls]["f1"] for k in xs]
        tcut_vals.extend(ys_c)
        ax.plot(xs, ys_c, "s--", lw=1.4, label=f"{cls} F1", color=col)
    ymin1 = min(0.5, max(0.0, min(tcut_vals) - 0.06)) if tcut_vals else 0.0
    ax.set_ylim(ymin1, 1.02); ax.set_title("1. Streaming Prefix Performance vs. Season Day"); ax.set_ylabel("F1 Score"); ax.grid(alpha=0.25); ax.legend(fontsize=8)

    # Panel 2: Brightness m_base
    ax = axes[0, 1]
    xm = [k for k, _, _ in MBASE_BINS]
    mb_vals = [summary["by_mbase"][k]["macro_f1"] for k in xm]
    ax.plot(xm, mb_vals, "o-", lw=2.2, label="Macro-F1 vs m_base", color="#7c3aed")
    for cls, col in [("PSPL", "#0ea5e9"), ("NonPSPL", "#ef4444"), ("Transit", "#f59e0b"), ("EclipsingBinary", "#a855f7")]:
        ys_m = [summary["by_mbase"][k]["per_class"][cls]["f1"] for k in xm]
        mb_vals.extend(ys_m)
        ax.plot(xm, ys_m, "s--", lw=1.4, label=f"{cls} F1", color=col)
    ymin2 = min(0.5, max(0.0, min(mb_vals) - 0.06)) if mb_vals else 0.0
    ax.set_ylim(ymin2, 1.02); ax.set_title("2. Performance vs. Baseline Brightness (F146 AB)"); ax.set_ylabel("F1 Score"); ax.grid(alpha=0.25); ax.legend(fontsize=8)

    # Panel 3: Cascade Stage 0/1/2 Bar Summary
    ax = axes[0, 2]
    ce = summary["cascade_evaluation"]
    c_labels = ["Stg0 Flat/Act\nROC-AUC", "Stg1 4-SC|Act\nMacro-F1", "Stg2 uLens\nMacro-F1", "Stg2 Dippers\nMacro-F1", "Stg2 Periodic\nMacro-F1", "Stg2 Outburst\nMacro-F1", "BEB<0.25 vs\nTran ROC"]
    c_vals = [
        ce["stage0_flat_vs_active"]["roc_auc"],
        ce["stage1_superclass_given_active"]["macro_f1"],
        ce["stage2_intra_superclass"]["Microlensing"]["macro_f1"],
        ce["stage2_intra_superclass"]["Dippers"]["macro_f1"],
        ce["stage2_intra_superclass"]["Periodic"]["macro_f1"],
        ce["stage2_intra_superclass"]["Outbursts"]["macro_f1"],
        ce["stage2_transit_vs_diluted_beb_active_fs_lt_025"]["roc_auc"],
    ]
    bars = ax.bar(c_labels, c_vals, color=["#2563eb", "#0ea5e9", "#ef4444", "#f59e0b", "#8b5cf6", "#10b981", "#ec4899"], alpha=0.88)
    for b, v in zip(bars, c_vals):
        ax.text(b.get_x() + b.get_width() / 2, v + 0.008, f"{v:.3f}", ha="center", va="bottom", fontsize=7.5, fontweight="bold")
    ymin3 = min(0.5, max(0.0, min(c_vals) - 0.08)) if c_vals else 0.0
    ax.set_ylim(ymin3, 1.06); ax.set_title("3. Hierarchical Cascade Performance (Stage 0 -> 2)"); ax.tick_params(axis="x", labelsize=7.5); ax.grid(alpha=0.25, axis="y")

    # Panel 4: Log-scale Tail False-Alarm Rates
    ax = axes[1, 0]
    tlabels = [f"{t:.2f}" for t in TAIL_THRESHOLDS]
    for key, lbl, col in [
        ("flat_to_nonpspl", "Flat -> NonPSPL", "#ef4444"),
        ("flat_to_ffp", "Flat -> FFP", "#06b6d4"),
        ("flat_to_transit", "Flat -> Transit", "#f59e0b"),
        ("true_pspl_to_nonpspl", "True PSPL -> NonPSPL", "#0ea5e9"),
        ("diluted_beb_active_to_transit", "Diluted Active BEB (fs<0.25) -> Transit", "#a855f7"),
    ]:
        ys = [max(summary["tail_rates"][key][f"p>={t:.2f}"], 1e-7) for t in TAIL_THRESHOLDS]
        ax.semilogy(tlabels, ys, "o-", lw=1.8, label=lbl, color=col)
    ax.set_title("4. Log-Scale Tail False-Alarm Rates vs. Threshold")
    ax.set_xlabel("Probability Threshold"); ax.set_ylabel("False-Alarm Rate (log10)"); ax.grid(True, which="both", alpha=0.25); ax.legend(fontsize=8)

    # Panel 5: Classwise ECE & Proper Scoring Summary
    ax = axes[1, 1]
    pu = summary["probability_and_uncertainty"]
    cw_vals = [pu["classwise_ece"].get(c, 0.0) * 100.0 for c in CLASS_NAMES_V2]
    ax.barh([c[:10] for c in CLASS_NAMES_V2], cw_vals, color="#0ea5e9", alpha=0.85)
    ax.invert_yaxis()
    ax.set_xlabel("One-vs-Rest Classwise ECE (%)")
    ax.set_title(f"5. Per-Class Calibration (ECE={pu['ece']*100:.2f}%, Brier={pu['brier_score']:.4f}, AURC={pu['selective_classification']['aurc']:.5f})")
    ax.grid(alpha=0.25, axis="x")

    # Panel 6: Horvitz-Thompson Population-Reweighted 10x10 Confusion Matrix
    ax = axes[1, 2]
    cm = np.asarray(summary["cm_invw"], dtype=np.float64)
    cm_n = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1e-12)
    im = ax.imshow(cm_n, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(N_CLASSES_V2)); ax.set_yticks(range(N_CLASSES_V2))
    ax.set_xticklabels([c[:6] for c in CLASS_NAMES_V2], rotation=40, ha="right", fontsize=8)
    ax.set_yticklabels([c[:6] for c in CLASS_NAMES_V2], fontsize=8)
    ax.set_title("6. Horvitz-Thompson Population-Reweighted Confusion Matrix")
    for i in range(N_CLASSES_V2):
        for j in range(N_CLASSES_V2):
            v = cm_n[i, j]
            if v >= 0.01 or i == j:
                ax.text(j, i, f"{v*100:.1f}", ha="center", va="center", fontsize=6.5, color="white" if v > 0.55 else "#111827")
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)

    fig.tight_layout()
    out_png.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out_png)
    plt.close(fig)
    return str(out_png)


def main() -> None:
    ap = argparse.ArgumentParser(description="Run exact streaming stress-test, cascade & probability audit on unseen BinML v2.2 shards.")
    ap.add_argument("--ckpt", required=True, help="Path to calibrated binml_v22_s*.pt checkpoint")
    ap.add_argument("--shards", required=True, help="Glob pattern of unseen .npz shards")
    ap.add_argument("--out-dir", required=True, help="Output directory for stress-test JSON & PNG")
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "mps", "cpu"])
    ap.add_argument("--batch-size", type=int, default=512)
    args = ap.parse_args()

    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available() else "cpu"))
    else:
        device = torch.device(args.device)

    model, cal, maha, conf_q95, meta = load_v2_checkpoint(args.ckpt, device)
    paths = sorted(glob.glob(args.shards))
    if not paths:
        raise FileNotFoundError(f"No shards matched {args.shards}")

    acc = empty_accumulator()
    for p in paths:
        with np.load(p) as d:
            shard = {k: d[k] for k in d.files}
        score_shard_into_acc(
            acc, model, cal, maha, conf_q95, shard, device,
            batch_size=args.batch_size,
            src_prior=meta.get("_src_prior"),
            src_prior_origin=str(meta.get("_src_prior_origin", "")),
        )

    summary = summarize_accumulator(acc)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "stress_test_summary.json").write_text(json.dumps(summary, indent=2))
    png = save_stress_test_plot(summary, out_dir / "stress_test_diagnostics.png")
    print(f"Stress-test complete ({summary['n_events']:,} events across {summary['n_shards']} shards) -> {png}")
    print(json.dumps({
        "overall_macro_f1": summary["overall_unweighted"]["macro_f1"],
        "inv_keep_prob_macro_f1": summary["overall_inv_keep_prob_weighted"]["macro_f1"],
        "roman_bulge_sky_prior_96pct_flat": summary["roman_bulge_sky_prior_96pct_flat"]["macro_f1"],
        "cascade_stage0": summary["cascade_evaluation"]["stage0_flat_vs_active"],
        "probability_and_uncertainty": summary["probability_and_uncertainty"],
        "tail_rates": summary["tail_rates"],
    }, indent=2))


if __name__ == "__main__":
    main()
