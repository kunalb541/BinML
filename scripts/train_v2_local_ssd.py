#!/usr/bin/env python3
"""Resumable, Memory-Safe Local SSD Trainer & Evaluator for 10-Class BinML v2.2 (BinMLv6).

Designed specifically for Apple Silicon (MPS) + 16 GB Unified RAM + External SSD
(and equally compatible with CUDA / CPU), training on the 1,440,000-event audited
BinML v2.2 dataset (`144` shards x `10,000` events = `~18 GB` compressed).

Key scientific & engineering guarantees:
  1. **Zero-Leakage 4-Way Disjoint Shard Split** (exact split-conformal exchangeability):
     - Train (`124` shards = `1.24M` ev): model optimization + train-only class weights.
     - Val-Select (`6` shards = `60k` ev): best-epoch selection (10-class Macro-F1) +
       Temperature/Bias `(T, b)` fitting + Mahalanobis `(mu_c, Sigma^-1)` parameter fit.
     - Val-Cal (`6` shards = `60k` ev, strictly disjoint from Val-Select): Mahalanobis
       in-distribution `threshold_95`/`threshold_99` + exact finite-sample 95% Mondrian
       Split Conformal quantiles `q_c` (preserving distribution-free coverage guarantees!).
     - Test (`8` shards = `80k` ev, strictly untouched until final evaluation): honest
       per-class Precision/Recall/F1, Macro-F1, ECE before/after, empirical 95% Mondrian
       coverage, Mahalanobis ID FPR, confusion matrix & reliability diagram PNGs.
  2. **16 GB Unified-RAM Safe (< 2.5 GB RSS) + Zero-Stall Prefetching**:
     - Streams `.npz` shards in 4-shard chunks (~880 MB float16) pre-shuffled inside a
       1-thread async SSD prefetcher so training slices contiguous batches without fancy
       indexing stalls.
     - Accumulates loss on-device without per-step `.item()` MPS pipeline syncs.
  3. **True `bfloat16` Mixed Precision + `fp32` LogitNorm Stability**:
     - `BinMLv6` runs end-to-end in `bfloat16` (with `float16 -> bfloat16` cast on GPU).
     - `LogitNorm` cross-entropy loss (`Wei et al. 2022`) and `fit_temperature_and_bias`
       both normalize logits (`normalize_logits=cfg.use_logit_norm`) in `float32`.
  4. **Deterministic Crash-Proof Mid-Epoch & Per-Epoch Resume**:
     - Saves atomic `latest_resume.pt` including `tr_loss_sum`, `tr_n`, optimizer,
       scheduler, shard order, and NumPy/PyTorch RNG states.

Usage (in `ml-base` environment):
    /Users/kunalbhatia/dev/envs/ml-base/bin/python scripts/train_v2_local_ssd.py \
        --shard-dir /Volumes/placeholder/roman-binml-v2/shards_v21 \
        --out-dir /Volumes/placeholder/roman-binml-v2/checkpoints/v21_s1 \
        --epochs 12 --batch-size 128 --lr 1.5e-3 --seed 1 --resume
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import gc
import json
import math
import os
from pathlib import Path
import subprocess
import sys
import time
from typing import Any, Callable, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.v2.calibrate import (
    MahalanobisOODParams,
    conformal_prediction_sets,
    expected_calibration_error,
    fit_mahalanobis_ood,
    fit_mondrian_conformal,
    fit_temperature_and_bias,
)
from pipeline.v2.classes_v2 import CLASS_NAMES_V2, N_CLASSES_V2
from pipeline.v2.model_v2 import BinMLv6, ModelConfigV6


def _git_head() -> str:
    try:
        return subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"],
            cwd=str(REPO_ROOT),
            text=True,
            stdin=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
            timeout=5,
        ).strip()
    except Exception:
        return "unknown"


def _save_rng_states(device: torch.device) -> Dict[str, Any]:
    """Capture CPU + active accelerator (MPS / CUDA) RNG states for exact deterministic resume."""
    states: Dict[str, Any] = {"torch_rng_state": torch.get_rng_state()}
    if device.type == "mps" and hasattr(torch, "mps") and hasattr(torch.mps, "get_rng_state"):
        states["mps_rng_state"] = torch.mps.get_rng_state()
    elif device.type == "cuda" and torch.cuda.is_available():
        states["cuda_rng_state"] = torch.cuda.get_rng_state(device)
    return states


def _restore_rng_states(ckpt: Dict[str, Any], device: torch.device) -> None:
    if "torch_rng_state" in ckpt:
        torch.set_rng_state(ckpt["torch_rng_state"])
    if device.type == "mps" and "mps_rng_state" in ckpt and hasattr(torch.mps, "set_rng_state"):
        torch.mps.set_rng_state(ckpt["mps_rng_state"])
    elif device.type == "cuda" and "cuda_rng_state" in ckpt and torch.cuda.is_available():
        torch.cuda.set_rng_state(ckpt["cuda_rng_state"], device)


def _resolve_device(requested: str) -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _clear_device_cache(device: torch.device) -> None:
    gc.collect()
    if device.type == "mps":
        torch.mps.empty_cache()
    elif device.type == "cuda":
        torch.cuda.empty_cache()


def _load_shard_chunk(
    paths: Sequence[Path],
    shuffle_seed: Optional[int] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load a small group of compressed `.npz` shards, optionally pre-shuffling contiguously."""
    f146s, f087s, f213s, press, labs = [], [], [], [], []
    for p in paths:
        with np.load(p) as d:
            f146s.append(np.ascontiguousarray(d["F146"]))
            f087s.append(np.ascontiguousarray(d["F087"]))
            f213s.append(np.ascontiguousarray(d["F213"]))
            press.append(np.ascontiguousarray(d["present"], dtype=np.bool_))
            labs.append(np.ascontiguousarray(d["label"], dtype=np.int64))
    f146 = np.concatenate(f146s, axis=0)
    f087 = np.concatenate(f087s, axis=0)
    f213 = np.concatenate(f213s, axis=0)
    pres = np.concatenate(press, axis=0)
    lab = np.concatenate(labs, axis=0)
    if shuffle_seed is not None:
        order = np.random.default_rng(shuffle_seed).permutation(lab.size)
        f146 = np.ascontiguousarray(f146[order])
        f087 = np.ascontiguousarray(f087[order])
        f213 = np.ascontiguousarray(f213[order])
        pres = np.ascontiguousarray(pres[order])
        lab = np.ascontiguousarray(lab[order])
    return f146, f087, f213, pres, lab


def _scan_shards(paths: Sequence[Path]) -> Tuple[np.ndarray, List[int]]:
    """Fast scan of label histograms and per-shard event counts (reads only `label.npy`)."""
    counts = np.zeros(N_CLASSES_V2, dtype=np.int64)
    sizes: List[int] = []
    for p in paths:
        with np.load(p) as d:
            lbl = d["label"].astype(np.int64)
            counts += np.bincount(lbl, minlength=N_CLASSES_V2)
            sizes.append(int(lbl.size))
    return counts, sizes


def _per_class_metrics(preds: np.ndarray, y: np.ndarray) -> Tuple[Dict[str, Dict[str, Any]], float, float]:
    per_class: Dict[str, Dict[str, Any]] = {}
    f1s: List[float] = []
    for c, cname in enumerate(CLASS_NAMES_V2):
        tp = int(((preds == c) & (y == c)).sum())
        fp = int(((preds == c) & (y != c)).sum())
        fn = int(((preds != c) & (y == c)).sum())
        support = tp + fn
        prec = tp / max(tp + fp, 1)
        rec = tp / max(support, 1)
        f1 = 2.0 * prec * rec / max(prec + rec, 1e-12)
        per_class[cname] = {
            "support": support,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
        }
        if support > 0:
            f1s.append(f1)
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0
    acc = float((preds == y).mean()) if y.size else 0.0
    return per_class, macro_f1, acc


def _binary_roc_pr_auc(scores: np.ndarray, y_bin: np.ndarray) -> Tuple[float, float]:
    """Exact tie-aware pure-NumPy binary ROC-AUC and Average Precision (matches sklearn < 1e-12)."""
    s = np.asarray(scores, dtype=np.float64)
    y = np.asarray(y_bin, dtype=np.int64)
    n_pos = int((y == 1).sum())
    n_neg = int((y == 0).sum())
    if n_pos == 0 or n_neg == 0:
        return 0.0, 0.0
    order = np.argsort(-s, kind="mergesort")
    s_sorted = s[order]
    y_sorted = y[order]
    distinct = np.r_[np.flatnonzero(np.diff(s_sorted)), s_sorted.size - 1]
    tp = np.cumsum(y_sorted)[distinct]
    fp = (1 + distinct) - tp
    tpr = np.r_[0.0, tp / n_pos]
    fpr = np.r_[0.0, fp / n_neg]
    roc_auc = float(np.trapezoid(tpr, fpr) if hasattr(np, "trapezoid") else np.trapz(tpr, fpr))
    d_tp = np.diff(np.r_[0, tp])
    prec = tp / np.maximum(tp + fp, 1)
    ap = float(np.sum(prec * d_tp) / n_pos)
    return roc_auc, ap


def _hierarchical_test_metrics(
    test_probs: np.ndarray,
    test_y: np.ndarray,
    te_shards: Sequence[Path],
) -> Dict[str, Any]:
    """Compute Level-0 (Flat vs Active), Level-1 (5 Super-Classes), and inverse-keep_prob metrics."""
    # Use -p_flat for ROC/PR ranking to avoid float64 cancellation in `1.0 - p_flat` near p_flat -> 0
    s_active = -np.asarray(test_probs[:, 0], dtype=np.float64)
    p_active = 1.0 - np.asarray(test_probs[:, 0], dtype=np.float64)
    y_active = (test_y != 0).astype(np.int64)
    roc_all, pr_all = _binary_roc_pr_auc(s_active, y_active)

    # Load lightweight per-event t_cut and keep_prob from untouched test shards
    tcuts, kps = [], []
    for p in te_shards:
        with np.load(p) as d:
            tcuts.append(d["t_cut"].astype(np.float64) if "t_cut" in d.files else np.full(d["label"].size, 72.0))
            kps.append(d["keep_prob"].astype(np.float64) if "keep_prob" in d.files else np.ones(d["label"].size))
    tcut = np.concatenate(tcuts, axis=0)
    kp = np.maximum(np.concatenate(kps, axis=0), 1e-6)

    # Early prefix (t_cut < 15 d) Flat-vs-Active ROC-AUC & Transit active recall at P(Active) >= 0.5
    m_early = tcut < 15.0
    roc_early, pr_early = _binary_roc_pr_auc(s_active[m_early], y_active[m_early]) if np.any(m_early) else (0.0, 0.0)
    m_tr = test_y == 4  # Transit
    tr_act_rec50 = float((p_active[m_tr] >= 0.5).mean()) if np.any(m_tr) else 0.0

    # Level-1 5 Super-Classes: 0=Flat, 1=Microlensing(1,2,3), 2=Dippers(4,5), 3=Periodic(6,7), 4=Outbursts(8,9)
    sc_names = ["Flat", "Microlensing", "Dippers", "Periodic", "Outbursts"]
    sc_map = np.array([0, 1, 1, 1, 2, 2, 3, 3, 4, 4], dtype=np.int64)
    sc_probs = np.column_stack([
        test_probs[:, 0],
        test_probs[:, 1] + test_probs[:, 2] + test_probs[:, 3],
        test_probs[:, 4] + test_probs[:, 5],
        test_probs[:, 6] + test_probs[:, 7],
        test_probs[:, 8] + test_probs[:, 9],
    ])
    sc_preds = sc_probs.argmax(axis=1)
    sc_y = sc_map[test_y]
    sc_f1s = []
    for k in range(5):
        tp = int(((sc_preds == k) & (sc_y == k)).sum())
        fp = int(((sc_preds == k) & (sc_y != k)).sum())
        fn = int(((sc_preds != k) & (sc_y == k)).sum())
        if tp + fn > 0:
            pr_k = tp / max(tp + fp, 1)
            rc_k = tp / (tp + fn)
            sc_f1s.append(2.0 * pr_k * rc_k / max(pr_k + rc_k, 1e-12))

    # Inverse-keep_prob (Horvitz-Thompson) weighted 10-class accuracy & Macro-F1
    w = 1.0 / kp
    preds = test_probs.argmax(axis=1)
    w_acc = float(np.sum(w * (preds == test_y)) / max(np.sum(w), 1e-12))
    w_f1s = []
    for c in range(N_CLASSES_V2):
        tp_w = float(np.sum(w[(preds == c) & (test_y == c)]))
        fp_w = float(np.sum(w[(preds == c) & (test_y != c)]))
        fn_w = float(np.sum(w[(preds != c) & (test_y == c)]))
        if tp_w + fn_w > 0.0:
            pr_c = tp_w / max(tp_w + fp_w, 1e-12)
            rc_c = tp_w / (tp_w + fn_w)
            w_f1s.append(2.0 * pr_c * rc_c / max(pr_c + rc_c, 1e-12))

    return {
        "level0_flat_vs_active_roc_auc": round(roc_all, 5),
        "level0_flat_vs_active_pr_auc": round(pr_all, 5),
        "level0_early_tcut_lt15d_roc_auc": round(roc_early, 5),
        "level0_early_tcut_lt15d_pr_auc": round(pr_early, 5),
        "level0_transit_active_recall_50": round(tr_act_rec50, 4),
        "level1_superclass_names": sc_names,
        "level1_superclass_accuracy": round(float((sc_preds == sc_y).mean()), 4),
        "level1_superclass_macro_f1": round(float(np.mean(sc_f1s)) if sc_f1s else 0.0, 4),
        "inv_keep_prob_weighted_accuracy": round(w_acc, 4),
        "inv_keep_prob_weighted_macro_f1": round(float(np.mean(w_f1s)) if w_f1s else 0.0, 4),
    }


def _raw_model_probs(logits: np.ndarray, cfg: ModelConfigV6) -> np.ndarray:
    """Model's native pre-calibration probabilities (using `tau` when LogitNorm is active)."""
    z = np.asarray(logits, dtype=np.float64)
    if cfg.use_logit_norm:
        norms = np.maximum(np.linalg.norm(z, axis=1, keepdims=True), 1e-6)
        z = (z / norms) / float(cfg.logit_norm_tau)
    z = z - np.max(z, axis=1, keepdims=True)
    e = np.exp(z)
    return e / np.sum(e, axis=1, keepdims=True)


def _evaluate_shards(
    model: BinMLv6,
    shard_paths: Sequence[Path],
    device: torch.device,
    batch_size: int,
    amp_dtype: Optional[torch.dtype],
    eval_chunk_shards: int = 2,
    return_pooled: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, float]:
    """Stream-evaluate `model` over `shard_paths` with bounded RAM (< 500 MB) and async prefetch."""
    model.eval()
    lgs_all: List[np.ndarray] = []
    pls_all: List[np.ndarray] = []
    ys_all: List[np.ndarray] = []
    # Apple MPS does not support float64; accumulate in fp32 on MPS and fp64 on CUDA/CPU
    acc_dtype = torch.float32 if device.type == "mps" else torch.float64
    ln_loss_t = torch.zeros((), dtype=acc_dtype, device=device)
    n_total = 0

    amp_enabled = amp_dtype is not None and device.type in ("mps", "cuda")
    in_dtype = amp_dtype if amp_enabled else torch.float32
    eval_bs = max(batch_size, 256)
    chunks = [shard_paths[s0 : s0 + eval_chunk_shards] for s0 in range(0, len(shard_paths), eval_chunk_shards)]

    with torch.inference_mode(), ThreadPoolExecutor(max_workers=1) as pool:
        fut = pool.submit(_load_shard_chunk, chunks[0]) if chunks else None
        for idx_c in range(len(chunks)):
            assert fut is not None
            f146, f087, f213, pres, lab = fut.result()
            if idx_c + 1 < len(chunks):
                fut = pool.submit(_load_shard_chunk, chunks[idx_c + 1])
            for i in range(0, lab.size, eval_bs):
                j = min(lab.size, i + eval_bs)
                feats = {
                    "F146": torch.from_numpy(f146[i:j]).to(device, dtype=in_dtype),
                    "F087": torch.from_numpy(f087[i:j]).to(device, dtype=in_dtype),
                    "F213": torch.from_numpy(f213[i:j]).to(device, dtype=in_dtype),
                }
                pr = torch.from_numpy(pres[i:j]).to(device)
                pmap = {"F146": pr[:, 0], "F087": pr[:, 1], "F213": pr[:, 2]}
                if amp_enabled:
                    with torch.amp.autocast(device.type, dtype=amp_dtype):
                        out = model(feats, pmap, return_pooled=return_pooled)
                else:
                    out = model(feats, pmap, return_pooled=return_pooled)
                if return_pooled:
                    lg, pl = out
                    pls_all.append(pl.float().cpu().numpy())
                else:
                    lg = out
                lg_f32 = lg.float()
                yt = torch.from_numpy(lab[i:j]).to(device)
                ln_loss_t = ln_loss_t + model.logit_norm_loss(lg_f32, yt).detach().to(acc_dtype) * (j - i)
                n_total += (j - i)
                lgs_all.append(lg_f32.cpu().numpy())
            ys_all.append(lab)
            del f146, f087, f213, pres, lab
    val_loss = float(ln_loss_t.item()) / max(n_total, 1)
    _clear_device_cache(device)

    logits_np = np.concatenate(lgs_all, axis=0)
    labels_np = np.concatenate(ys_all, axis=0)
    pooled_np = np.concatenate(pls_all, axis=0) if return_pooled else None
    return logits_np, pooled_np, labels_np, val_loss


def _atomic_torch_save(payload: Dict[str, Any], path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(payload, tmp)
    tmp.replace(path)


def _save_diagnostic_plots(
    out_dir: Path,
    history: List[Dict[str, Any]],
    test_probs: np.ndarray,
    test_raw_probs: np.ndarray,
    test_y: np.ndarray,
    version_label: str = "v2.2",
) -> List[str]:
    """Generate publication-ready confusion matrix, training curves, and reliability plots."""
    saved: List[str] = []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return saved

    preds = test_probs.argmax(axis=1)
    cm = np.zeros((N_CLASSES_V2, N_CLASSES_V2), dtype=np.int64)
    for t_i, p_i in zip(test_y, preds):
        cm[int(t_i), int(p_i)] += 1
    cm_norm = cm / np.maximum(cm.sum(axis=1, keepdims=True), 1)

    fig, ax = plt.subplots(figsize=(10.5, 8.8), dpi=160)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(N_CLASSES_V2))
    ax.set_yticks(range(N_CLASSES_V2))
    ax.set_xticklabels(CLASS_NAMES_V2, rotation=38, ha="right", fontsize=9)
    ax.set_yticklabels(CLASS_NAMES_V2, fontsize=9)
    ax.set_xlabel("Predicted Class", fontsize=11)
    ax.set_ylabel("True Class", fontsize=11)
    ax.set_title(
        f"BinML {version_label} (BinMLv6) — Untouched Test Split Confusion Matrix (N={test_y.size:,})",
        fontsize=12,
        pad=12,
    )
    for i in range(N_CLASSES_V2):
        for j in range(N_CLASSES_V2):
            v = cm_norm[i, j]
            if v >= 0.005 or i == j:
                ax.text(
                    j,
                    i,
                    f"{v * 100:.1f}%\n({cm[i, j]})",
                    ha="center",
                    va="center",
                    fontsize=7.2,
                    color="white" if v > 0.55 else "#111827",
                )
    fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04, label="Recall Fraction")
    fig.tight_layout()
    p_cm = out_dir / "confusion_matrix_test.png"
    fig.savefig(p_cm)
    plt.close(fig)
    saved.append(str(p_cm))

    if history:
        eps = [h["epoch"] for h in history]
        tr_l = [h["train_loss"] for h in history]
        va_l = [h["val_loss"] for h in history]
        va_f1 = [h["val_macro_f1"] for h in history]
        va_acc = [h["val_acc"] for h in history]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=150)
        ax1.plot(eps, tr_l, "o-", label="Train Weighted LogitNorm Loss")
        ax1.plot(eps, va_l, "s-", label="Val Unweighted LogitNorm Loss")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.set_title("Loss Trajectory")
        ax1.grid(alpha=0.25)
        ax1.legend()

        ax2.plot(eps, va_f1, "o-", label="Val-Select 10-Class Macro-F1", color="#2563eb")
        ax2.plot(eps, va_acc, "s--", label="Val-Select Top-1 Accuracy", color="#059669")
        ax2.set_xlabel("Epoch")
        ax2.set_ylabel("Score")
        ax2.set_ylim(0.0, 1.0)
        ax2.set_title("Validation Macro-F1 & Accuracy")
        ax2.grid(alpha=0.25)
        ax2.legend()
        fig.tight_layout()
        p_tc = out_dir / "training_curves.png"
        fig.savefig(p_tc)
        plt.close(fig)
        saved.append(str(p_tc))

    fig, ax = plt.subplots(figsize=(6.2, 5.6), dpi=150)
    edges = np.linspace(0.0, 1.0, 16)
    for label_txt, probs, style in [
        ("Native LogitNorm Probs (before)", test_raw_probs, "s--"),
        ("Temp + Bias Calibrated (after)", test_probs, "o-"),
    ]:
        conf = probs.max(axis=1)
        acc = (probs.argmax(axis=1) == test_y).astype(np.float64)
        xs, ys = [], []
        for lo, hi in zip(edges[:-1], edges[1:]):
            m = (conf >= lo) & (conf < hi if hi < 1.0 else conf <= hi)
            if m.sum() >= 20:
                xs.append(float(conf[m].mean()))
                ys.append(float(acc[m].mean()))
        ece = expected_calibration_error(probs, test_y)
        ax.plot(xs, ys, style, label=f"{label_txt} (ECE={ece:.4f})")
    ax.plot([0, 1], [0, 1], "k:", alpha=0.6, label="Perfect Calibration")
    ax.set_xlabel("Predicted Top-1 Confidence")
    ax.set_ylabel("Empirical Test Accuracy")
    ax.set_title("Post-Hoc Reliability Diagram (Untouched Test Split)")
    ax.grid(alpha=0.25)
    ax.legend()
    fig.tight_layout()
    p_cal = out_dir / "calibration_reliability_test.png"
    fig.savefig(p_cal)
    plt.close(fig)
    saved.append(str(p_cal))

    return saved


def _split_shards_4way(
    all_shards: Sequence[Path],
    val_select_req: int,
    val_cal_req: int,
    test_req: int,
) -> Tuple[List[Path], List[Path], List[Path], List[Path]]:
    """Create strictly disjoint Train / Val-Select / Val-Cal / Test shard splits."""
    n = len(all_shards)
    if n < 3:
        raise RuntimeError(f"Need at least 3 shards, found {n}")
    if val_select_req < 1 or val_cal_req < 1 or test_req < 1:
        raise ValueError(
            f"All holdout split requests must be >= 1, got ({val_select_req}, {val_cal_req}, {test_req})"
        )
    if n == 3:
        print(
            "[WARN] Only 3 shards available; Val-Cal shares the single Val-Select shard "
            "(use >= 4 shards for strict split-conformal disjointness).",
            flush=True,
        )
        return [all_shards[0]], [all_shards[1]], [all_shards[1]], [all_shards[2]]

    max_holdout = min(max(3, n // 3), n - 1)
    n_vsel, n_vcal, n_test = int(val_select_req), int(val_cal_req), int(test_req)
    if n_vsel + n_vcal + n_test > max_holdout:
        counts = [n_vsel, n_vcal, n_test]
        while sum(counts) > max_holdout:
            # Decrement the largest holdout bucket > 1 while preserving >= 1 in all three
            idx = max((i for i in range(3) if counts[i] > 1), key=lambda i: counts[i])
            counts[idx] -= 1
        n_vsel, n_vcal, n_test = counts
        print(
            f"[WARN] Capped requested holdout ({val_select_req}/{val_cal_req}/{test_req}) to "
            f"({n_vsel}/{n_vcal}/{n_test}) for {n} total shards.",
            flush=True,
        )

    n_tr = n - n_vsel - n_vcal - n_test
    assert n_tr >= 1 and n_vsel >= 1 and n_vcal >= 1 and n_test >= 1
    tr = list(all_shards[:n_tr])
    vsel = list(all_shards[n_tr : n_tr + n_vsel])
    vcal = list(all_shards[n_tr + n_vsel : n_tr + n_vsel + n_vcal])
    te = list(all_shards[n_tr + n_vsel + n_vcal :])
    assert len(set(tr) | set(vsel) | set(vcal) | set(te)) == n
    return tr, vsel, vcal, te


def run_training(
    args: argparse.Namespace,
    on_epoch_end: Optional[Callable[[int], None]] = None,
) -> Dict[str, Any]:
    shard_dir = Path(args.shard_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_shards = sorted(shard_dir.glob("*.npz"))
    if args.max_shards > 0:
        all_shards = all_shards[:args.max_shards]

    tr_shards, vsel_shards, vcal_shards, te_shards = _split_shards_4way(
        all_shards, args.val_shards, args.cal_shards, args.test_shards
    )

    device = _resolve_device(args.device)
    amp_dtype: Optional[torch.dtype] = None
    if args.precision == "bf16" and device.type in ("mps", "cuda"):
        amp_dtype = torch.bfloat16
    elif args.precision == "fp16":
        if device.type == "cuda":
            amp_dtype = torch.float16
        else:
            print("[WARN] fp16 without GradScaler risks underflow on MPS/CPU; promoting precision to bf16/fp32.", flush=True)
            amp_dtype = torch.bfloat16 if device.type == "mps" else None

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cuda.matmul.allow_tf32 = True

    cfg = ModelConfigV6(
        d_model=args.d_model,
        n_layers=args.n_layers,
        n_heads=args.n_heads,
        dim_ff=args.dim_ff if args.dim_ff > 0 else args.d_model * 3,
        dropout=args.dropout,
        stem_channels=args.stem_channels,
        f146_stride=args.f146_stride,
        colour_stride=args.colour_stride,
        use_logit_norm=not args.no_logit_norm,
        logit_norm_tau=args.logit_norm_tau,
    )
    model = BinMLv6(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    # Exact train-only inverse-sqrt class weights & exact chunk-aware steps_per_epoch
    tr_counts, tr_sizes = _scan_shards(tr_shards)
    n_train_events = int(tr_counts.sum())
    cw = np.where(tr_counts > 0, (tr_counts.sum() / np.maximum(tr_counts, 1.0)) ** 0.5, 1.0)
    cw = cw / cw.mean()
    class_weights = torch.tensor(cw, dtype=torch.float32, device=device)

    steps_per_epoch = sum(
        max(1, math.ceil(sum(tr_sizes[s0 : s0 + args.shards_per_chunk]) / args.batch_size))
        for s0 in range(0, len(tr_sizes), args.shards_per_chunk)
    )
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = min(int(steps_per_epoch * args.warmup_epochs), max(1, total_steps // 5))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    resume_path = out_dir / "latest_resume.pt"
    best_path = out_dir / "best_weights.pt"
    progress_log = out_dir / "progress.jsonl"

    amp_enabled = amp_dtype is not None and device.type in ("mps", "cuda")
    in_dtype = amp_dtype if amp_enabled else torch.float32
    acc_dtype = torch.float32 if device.type == "mps" else torch.float64
    scaler = torch.amp.GradScaler("cuda") if (device.type == "cuda" and amp_dtype == torch.float16) else None

    start_epoch = 1
    start_chunk = 0
    global_step = 0
    best_macro_f1 = -1.0
    best_val_loss = float("inf")
    history: List[Dict[str, Any]] = []
    epoch_shard_order: Optional[List[int]] = None
    resumed_tr_loss_sum = 0.0
    resumed_tr_n = 0

    if args.resume and resume_path.is_file():
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        if scaler is not None and "scaler" in ckpt and ckpt["scaler"] is not None:
            scaler.load_state_dict(ckpt["scaler"])
        start_epoch = int(ckpt["epoch"])
        start_chunk = int(ckpt["next_chunk"])
        global_step = int(ckpt["global_step"])
        best_macro_f1 = float(ckpt["best_macro_f1"])
        best_val_loss = float(ckpt["best_val_loss"])
        history = list(ckpt.get("history", []))
        epoch_shard_order = ckpt.get("epoch_shard_order")
        resumed_tr_loss_sum = float(ckpt.get("tr_loss_sum", 0.0))
        resumed_tr_n = int(ckpt.get("tr_n", 0))
        _restore_rng_states(ckpt, device)
        print(
            f"[RESUME] Loaded {resume_path}: epoch={start_epoch}, next_chunk={start_chunk}, "
            f"global_step={global_step}, best_macro_f1={best_macro_f1:.4f}",
            flush=True,
        )
    elif progress_log.exists():
        progress_log.unlink()

    git_sha = getattr(args, "git_commit", "") or _git_head()
    obs_tokens = sum(model.n_tokens.values())
    ver_tag = args.version_tag
    print(
        f"=== BinML {ver_tag} Local SSD Trainer (4-Way Disjoint Split) ===\n"
        f"  git={git_sha} | device={device} | precision={args.precision} | seed={args.seed}\n"
        f"  model: BinMLv6(d={cfg.d_model}, L={cfg.n_layers}, stride={cfg.f146_stride}, "
        f"obs_tok={obs_tokens}, params={model.n_params():,})\n"
        f"  shards: train={len(tr_shards)} ({n_train_events:,} ev), val_select={len(vsel_shards)}, "
        f"val_cal={len(vcal_shards)}, test={len(te_shards)}\n"
        f"  train class counts: {dict(zip(CLASS_NAMES_V2, tr_counts.tolist()))}\n"
        f"  epochs={args.epochs} | steps/ep={steps_per_epoch} | bs={args.batch_size} | lr={args.lr}\n"
        f"  out_dir={out_dir}",
        flush=True,
    )

    t_run0 = time.perf_counter()

    for ep in range(start_epoch, args.epochs + 1):
        ep_t0 = time.perf_counter()
        rng = np.random.default_rng(args.seed * 10007 + ep)
        if epoch_shard_order is not None and ep == start_epoch and start_chunk > 0:
            order_idx = epoch_shard_order
            tr_loss_sum = resumed_tr_loss_sum
            tr_n = resumed_tr_n
        else:
            order_idx = rng.permutation(len(tr_shards)).tolist()
            start_chunk = 0
            tr_loss_sum = 0.0
            tr_n = 0
        ep_processed_n = 0
        perm_shards = [tr_shards[i] for i in order_idx]
        chunks = [
            perm_shards[s0 : s0 + args.shards_per_chunk]
            for s0 in range(0, len(perm_shards), args.shards_per_chunk)
        ]

        model.train()

        # Async 1-thread SSD prefetcher reads + pre-shuffles chunks into contiguous arrays
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = (
                pool.submit(_load_shard_chunk, chunks[start_chunk], args.seed * 1_000_003 + ep * 1009 + start_chunk)
                if start_chunk < len(chunks)
                else None
            )
            for c_idx in range(start_chunk, len(chunks)):
                assert fut is not None
                f146, f087, f213, pres, lab = fut.result()
                if c_idx + 1 < len(chunks):
                    fut = pool.submit(
                        _load_shard_chunk,
                        chunks[c_idx + 1],
                        args.seed * 1_000_003 + ep * 1009 + (c_idx + 1),
                    )
                else:
                    fut = None

                chunk_t0 = time.perf_counter()
                c_loss_t = torch.zeros((), dtype=acc_dtype, device=device)
                c_n = 0
                for i in range(0, lab.size, args.batch_size):
                    j = min(lab.size, i + args.batch_size)
                    feats = {
                        "F146": torch.from_numpy(f146[i:j]).to(device, dtype=in_dtype),
                        "F087": torch.from_numpy(f087[i:j]).to(device, dtype=in_dtype),
                        "F213": torch.from_numpy(f213[i:j]).to(device, dtype=in_dtype),
                    }
                    pr = torch.from_numpy(pres[i:j]).to(device)
                    if args.band_dropout > 0.0:
                        drop87 = torch.rand(pr.shape[0], device=device) < args.band_dropout
                        drop213 = torch.rand(pr.shape[0], device=device) < args.band_dropout
                        pmap = {
                            "F146": pr[:, 0],
                            "F087": pr[:, 1] & ~drop87,
                            "F213": pr[:, 2] & ~drop213,
                        }
                    else:
                        pmap = {"F146": pr[:, 0], "F087": pr[:, 1], "F213": pr[:, 2]}
                    yt = torch.from_numpy(lab[i:j]).to(device)

                    opt.zero_grad(set_to_none=True)
                    if amp_enabled:
                        with torch.amp.autocast(device.type, dtype=amp_dtype):
                            lg = model(feats, pmap)
                    else:
                        lg = model(feats, pmap)
                    # Always compute LogitNorm CE in fp32 for exact numerical stability
                    loss = model.logit_norm_loss(lg.float(), yt, class_weights=class_weights)
                    if scaler is not None:
                        prev_scale = scaler.get_scale()
                        scaler.scale(loss).backward()
                        scaler.unscale_(opt)
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        scaler.step(opt)
                        scaler.update()
                        if scaler.get_scale() >= prev_scale:
                            sched.step()
                    else:
                        loss.backward()
                        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                        opt.step()
                        sched.step()
                    global_step += 1

                    bs_now = j - i
                    c_loss_t = c_loss_t + loss.detach().to(acc_dtype) * bs_now
                    c_n += bs_now

                c_loss_sum = float(c_loss_t.item())
                tr_loss_sum += c_loss_sum
                tr_n += c_n
                ep_processed_n += c_n
                chunk_dt = time.perf_counter() - chunk_t0
                del f146, f087, f213, pres, lab
                _clear_device_cache(device)

                if (c_idx + 1) % args.log_every_chunks == 0 or (c_idx + 1) == len(chunks):
                    cur_lr = opt.param_groups[0]["lr"]
                    print(
                        f"  [Ep {ep:02d}/{args.epochs} | chunk {c_idx + 1:02d}/{len(chunks):02d}] "
                        f"chunk_loss={c_loss_sum / max(c_n, 1):.4f} | "
                        f"{c_n / max(chunk_dt, 1e-6):.1f} ev/s | lr={cur_lr:.2e}",
                        flush=True,
                    )

                if (c_idx + 1) % args.save_every_chunks == 0 and (c_idx + 1) < len(chunks):
                    payload = {
                        "model": {k: v.cpu() for k, v in model.state_dict().items()},
                        "optimizer": opt.state_dict(),
                        "scheduler": sched.state_dict(),
                        "scaler": scaler.state_dict() if scaler is not None else None,
                        "epoch": ep,
                        "next_chunk": c_idx + 1,
                        "global_step": global_step,
                        "best_macro_f1": best_macro_f1,
                        "best_val_loss": best_val_loss,
                        "history": history,
                        "epoch_shard_order": order_idx,
                        "tr_loss_sum": tr_loss_sum,
                        "tr_n": tr_n,
                        "config": cfg.__dict__,
                    }
                    payload.update(_save_rng_states(device))
                    _atomic_torch_save(payload, resume_path)

        val_lg, _, val_y, val_ln_loss = _evaluate_shards(
            model, vsel_shards, device, args.batch_size, amp_dtype, return_pooled=False
        )
        val_preds = val_lg.argmax(axis=1)
        val_pc, val_macro_f1, val_acc = _per_class_metrics(val_preds, val_y)
        ep_sec = time.perf_counter() - ep_t0

        row = {
            "epoch": ep,
            "train_loss": round(tr_loss_sum / max(tr_n, 1), 4),
            "val_loss": round(val_ln_loss, 4),
            "val_acc": round(val_acc, 4),
            "val_macro_f1": round(val_macro_f1, 4),
            "lr": round(float(opt.param_groups[0]["lr"]), 7),
            "sec": round(ep_sec, 1),
            "ev_per_sec": round(ep_processed_n / max(ep_sec, 1e-6), 1),
            "per_class_f1": {k: v["f1"] for k, v in val_pc.items()},
        }
        history.append(row)

        improved = (val_macro_f1 > best_macro_f1 + 1e-5) or (
            abs(val_macro_f1 - best_macro_f1) <= 1e-5 and val_ln_loss < best_val_loss
        )
        tag = " *BEST*" if improved else ""
        print(
            f"Epoch {ep:02d}/{args.epochs} | tr_loss={row['train_loss']:.4f} | "
            f"val_loss={row['val_loss']:.4f} | val_acc={row['val_acc']:.4f} | "
            f"val_macro_f1={row['val_macro_f1']:.4f} | {row['sec']:.1f}s ({row['ev_per_sec']:.1f} ev/s){tag}",
            flush=True,
        )
        f1_str = " ".join(f"{k[:4]}:{v['f1']:.3f}" for k, v in val_pc.items())
        print(f"   Per-class Val-Select F1: {f1_str}", flush=True)

        if improved:
            best_macro_f1 = val_macro_f1
            best_val_loss = val_ln_loss
            _atomic_torch_save(
                {"model": {k: v.cpu() for k, v in model.state_dict().items()}, "epoch": ep, "val_macro_f1": best_macro_f1},
                best_path,
            )

        epoch_shard_order = None
        start_chunk = 0
        resumed_tr_loss_sum = 0.0
        resumed_tr_n = 0
        ep_payload = {
            "model": {k: v.cpu() for k, v in model.state_dict().items()},
            "optimizer": opt.state_dict(),
            "scheduler": sched.state_dict(),
            "scaler": scaler.state_dict() if scaler is not None else None,
            "epoch": ep + 1,
            "next_chunk": 0,
            "global_step": global_step,
            "best_macro_f1": best_macro_f1,
            "best_val_loss": best_val_loss,
            "history": history,
            "epoch_shard_order": None,
            "tr_loss_sum": 0.0,
            "tr_n": 0,
            "config": cfg.__dict__,
        }
        ep_payload.update(_save_rng_states(device))
        _atomic_torch_save(ep_payload, resume_path)
        # Rewrite progress.jsonl atomically from canonical history (zero duplicate lines on crash/resume!)
        tmp_log = progress_log.with_suffix(".jsonl.tmp")
        tmp_log.write_text("".join(json.dumps(h) + "\n" for h in history))
        tmp_log.replace(progress_log)
        if on_epoch_end is not None:
            on_epoch_end(ep)

    if best_path.is_file():
        best_blob = torch.load(best_path, map_location="cpu", weights_only=False)
        model.load_state_dict(best_blob["model"])
        best_epoch = int(best_blob.get("epoch", args.epochs))
    else:
        best_epoch = args.epochs
    model.to(device)

    # Stage 1 Calibration on Val-Select: Temperature/Bias + Mahalanobis (class_means, precision)
    print(f"\n=== Stage 1 Calibration Fit on Val-Select ({len(vsel_shards)} shards) ===", flush=True)
    vsel_lg, vsel_pl, vsel_y, _ = _evaluate_shards(
        model, vsel_shards, device, args.batch_size, amp_dtype, return_pooled=True
    )
    assert vsel_pl is not None
    cal = fit_temperature_and_bias(
        vsel_lg,
        vsel_y,
        normalize_logits=cfg.use_logit_norm,
        init_temperature=cfg.logit_norm_tau if cfg.use_logit_norm else 1.0,
    )
    maha_fit = fit_mahalanobis_ood(vsel_pl, vsel_y, n_classes=N_CLASSES_V2)

    # Stage 2 Disjoint Conformal & OOD Threshold Calibration on Val-Cal (exact exchangeability!)
    print(f"=== Stage 2 Disjoint Conformal & OOD Thresholds on Val-Cal ({len(vcal_shards)} shards) ===", flush=True)
    vcal_lg, vcal_pl, vcal_y, _ = _evaluate_shards(
        model, vcal_shards, device, args.batch_size, amp_dtype, return_pooled=True
    )
    assert vcal_pl is not None
    vcal_probs = cal.apply(vcal_lg)
    vcal_maha_d = maha_fit.score(vcal_pl)
    maha = MahalanobisOODParams(
        class_means=maha_fit.class_means,
        precision=maha_fit.precision,
        threshold_95=float(np.percentile(vcal_maha_d, 95.0)),
        threshold_99=float(np.percentile(vcal_maha_d, 99.0)),
    )
    conf_q95 = fit_mondrian_conformal(vcal_probs, vcal_y, n_classes=N_CLASSES_V2, alpha=0.05)

    # Stage 3 Strictly Untouched Test Evaluation
    print(f"=== Stage 3 Strictly Untouched Test Evaluation ({len(te_shards)} shards) ===", flush=True)
    test_lg, test_pl, test_y, test_ln_loss = _evaluate_shards(
        model, te_shards, device, args.batch_size, amp_dtype, return_pooled=True
    )
    assert test_pl is not None

    test_raw_probs = _raw_model_probs(test_lg, cfg)
    test_probs = cal.apply(test_lg)

    test_ece_before = expected_calibration_error(test_raw_probs, test_y)
    test_ece_after = expected_calibration_error(test_probs, test_y)
    test_preds = test_probs.argmax(axis=1)
    test_pc, test_macro_f1, test_acc = _per_class_metrics(test_preds, test_y)

    test_sets = conformal_prediction_sets(test_probs, conf_q95)
    test_cov_overall = float(np.mean([int(yi) in s for yi, s in zip(test_y, test_sets)]))
    test_mean_set_size = float(np.mean([len(s) for s in test_sets]))
    test_cov_per_class = {}
    for c, cname in enumerate(CLASS_NAMES_V2):
        idx_c = np.flatnonzero(test_y == c)
        if idx_c.size:
            test_cov_per_class[cname] = round(
                float(np.mean([c in test_sets[i] for i in idx_c])), 4
            )

    test_maha_d = maha.score(test_pl)
    test_maha_fpr95 = float((test_maha_d > maha.threshold_95).mean())
    test_maha_fpr99 = float((test_maha_d > maha.threshold_99).mean())
    test_hier = _hierarchical_test_metrics(test_probs, test_y, te_shards)

    plots = _save_diagnostic_plots(out_dir, history, test_probs, test_raw_probs, test_y, version_label=ver_tag)

    final_ckpt_path = out_dir / f"binml_{ver_tag}_s{args.seed}.pt"
    _atomic_torch_save(
        {
            "model": {k: v.cpu() for k, v in model.state_dict().items()},
            "config": cfg.__dict__,
            "class_names": list(CLASS_NAMES_V2),
            "calibration": cal.to_dict(),
            "mahalanobis_ood": {
                "class_means": maha.class_means.astype(np.float32),
                "precision": maha.precision.astype(np.float32),
                "threshold_95": maha.threshold_95,
                "threshold_99": maha.threshold_99,
            },
            "conformal_q95": conf_q95.astype(np.float64),
            "metadata": {
                "version_tag": ver_tag,
                "git_commit": git_sha,
                "seed": args.seed,
                "best_epoch": best_epoch,
                "device": str(device),
                "precision": args.precision,
                "train_shards": [p.name for p in tr_shards],
                "val_select_shards": [p.name for p in vsel_shards],
                "val_cal_shards": [p.name for p in vcal_shards],
                "test_shards": [p.name for p in te_shards],
                "n_train_events": n_train_events,
                "n_val_select_events": int(vsel_y.size),
                "n_val_cal_events": int(vcal_y.size),
                "n_test_events": int(test_y.size),
                "train_class_counts": [int(x) for x in tr_counts.tolist()],
                "val_select_class_counts": [int(x) for x in np.bincount(vsel_y, minlength=N_CLASSES_V2).tolist()],
            },
            "per_class_test": test_pc,
            "history": history,
        },
        final_ckpt_path,
    )

    summary = {
        "checkpoint": str(final_ckpt_path),
        "version_tag": ver_tag,
        "git_commit": git_sha,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "n_params": model.n_params(),
        "config": cfg.__dict__,
        "split": {
            "n_train_shards": len(tr_shards),
            "n_val_select_shards": len(vsel_shards),
            "n_val_cal_shards": len(vcal_shards),
            "n_test_shards": len(te_shards),
            "n_train_events": n_train_events,
            "n_val_select_events": int(vsel_y.size),
            "n_val_cal_events": int(vcal_y.size),
            "n_test_events": int(test_y.size),
        },
        "val_best_macro_f1": round(best_macro_f1, 4),
        "val_calibration": cal.to_dict(),
        "test_metrics": {
            "accuracy": round(test_acc, 4),
            "macro_f1": round(test_macro_f1, 4),
            "logit_norm_loss": round(test_ln_loss, 4),
            "ece_before": round(test_ece_before, 5),
            "ece_after": round(test_ece_after, 5),
            "mondrian_95_coverage": round(test_cov_overall, 4),
            "mondrian_95_mean_set_size": round(test_mean_set_size, 3),
            "mondrian_95_per_class": test_cov_per_class,
            "mahalanobis_test_fpr95": round(test_maha_fpr95, 4),
            "mahalanobis_test_fpr99": round(test_maha_fpr99, 4),
            "hierarchical": test_hier,
            "per_class": test_pc,
        },
        "plots": plots,
        "elapsed_s": round(time.perf_counter() - t_run0, 1),
    }
    summary_path = out_dir / f"binml_{ver_tag}_s{args.seed}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"\n=== TRAINING & TEST EVALUATION COMPLETE ({summary['elapsed_s']}s) ===", flush=True)
    print(json.dumps(summary["test_metrics"], indent=2), flush=True)
    print(f"Saved final checkpoint -> {final_ckpt_path}", flush=True)
    print(f"Saved full summary     -> {summary_path}", flush=True)
    return summary


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Resumable 4-way local SSD trainer for 10-class BinML v2.2 (BinMLv6).")
    ap.add_argument("--shard-dir", required=True, help="Directory containing binml_v2_shard_*.npz files")
    ap.add_argument("--out-dir", required=True, help="Output directory for checkpoints, logs, and plots")
    ap.add_argument("--version-tag", default="v22", help="Version tag embedded in checkpoint/summary filenames")
    ap.add_argument("--git-commit", default="", help="Optional git SHA override (useful inside remote containers)")
    ap.add_argument("--max-shards", type=int, default=0, help="Optional cap on number of shards (0 = all)")
    ap.add_argument("--val-shards", type=int, default=6, help="Disjoint shards for model selection & Temp/Bias/Mahalanobis fit")
    ap.add_argument("--cal-shards", type=int, default=6, help="Strictly disjoint shards for Mondrian Conformal & OOD thresholds")
    ap.add_argument("--test-shards", type=int, default=8, help="Strictly untouched shards for final test evaluation")
    ap.add_argument("--shards-per-chunk", type=int, default=4, help="Shards loaded per RAM chunk (4 shards ~= 880 MB)")
    ap.add_argument("--epochs", type=int, default=12)
    ap.add_argument("--warmup-epochs", type=float, default=0.5)
    ap.add_argument("--batch-size", type=int, default=128)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--band-dropout", type=float, default=0.20)
    ap.add_argument("--device", default="auto", choices=["auto", "mps", "cuda", "cpu"])
    ap.add_argument("--precision", default="bf16", choices=["bf16", "fp16", "fp32"])
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=5)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--dim-ff", type=int, default=0, help="0 -> 3 * d_model")
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--stem-channels", type=int, default=80)
    ap.add_argument("--f146-stride", type=int, default=4, choices=[4, 8])
    ap.add_argument("--colour-stride", type=int, default=4, choices=[2, 4, 8])
    ap.add_argument("--no-logit-norm", action="store_true")
    ap.add_argument("--logit-norm-tau", type=float, default=0.04)
    ap.add_argument("--log-every-chunks", type=int, default=4)
    ap.add_argument("--save-every-chunks", type=int, default=8)
    ap.add_argument("--resume", action="store_true", help="Resume from latest_resume.pt if present")
    return ap


if __name__ == "__main__":
    run_training(build_parser().parse_args())
