#!/usr/bin/env python3
"""Resumable, Memory-Safe Local SSD Trainer & Evaluator for 10-Class BinML v2.1 (BinMLv6).

Designed specifically for Apple Silicon (MPS) + 16 GB Unified RAM + External SSD
(and equally compatible with CUDA / CPU), training on the 1,440,000-event audited
BinML v2.1 dataset (`144` shards x `10,000` events = `18.74 GB` compressed).

Key scientific & engineering guarantees:
  1. **Zero-Leakage 3-Way Shard Split**:
     - Train: shards `0000 .. N-val-test-1` (default 128 shards = 1,280,000 events)
     - Val:   next `val_shards` (default 8 shards = 80,000 events) -> model selection
              (10-class Macro-F1) + post-hoc Temperature/Prior-Bias + Mahalanobis OOD
              + 95% Mondrian Split Conformal fitting.
     - Test:  final `test_shards` (default 8 shards = 80,000 events) -> strictly
              untouched until final evaluation (honest generalization metrics, ECE,
              empirical 95% Mondrian coverage per class, confusion matrix PNG).
  2. **16 GB Unified-RAM Safe (< 2.5 GB RSS)**:
     - Streams `.npz` shards from external SSD in small chunks (default 4 shards =
       40,000 events = ~880 MB float16) with a 1-thread async SSD prefetcher so MPS
       never stalls waiting for disk I/O.
     - Explicitly frees chunk arrays + calls `torch.mps.empty_cache()` between chunks.
  3. **Numerically Safe Mixed Precision (`bfloat16` on Apple M5 MPS / CUDA)**:
     - Transformer & conv forward pass runs in `torch.amp.autocast(device, bfloat16)`.
     - `LogitNorm` cross-entropy loss (`Wei et al. 2022`) and gradient clipping always
       run in `float32` for exact numerical stability.
     - 20% random `F087` / `F213` band-dropout during training prevents colour-presence
       shortcuts (`docs/scientific_verification_v2.md`).
  4. **Crash-Proof Mid-Epoch & Per-Epoch Resumability**:
     - Saves atomic `latest_resume.pt` after every `save_every_chunks` chunks and every
       epoch, plus `best.pt` whenever validation Macro-F1 improves.
     - Pass `--resume` to continue cleanly after a laptop sleep, reboot, or interrupt.
  5. **Full Public Verification Artifacts**:
     - Final self-contained checkpoint (`binml_v21_s<seed>.pt`) + JSON metrics +
       10x10 normalized Test confusion matrix PNG + training curves PNG + reliability
       diagram PNG.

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
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.nn.functional as F

REPO_ROOT = Path(__file__).resolve().parents[1]
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from pipeline.v2.calibrate import (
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
            stderr=subprocess.DEVNULL,
        ).strip()
    except Exception:
        return "unknown"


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
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Load a small group of compressed `.npz` shards as compact float16/bool/int64 arrays."""
    f146s, f087s, f213s, press, labs = [], [], [], [], []
    for p in paths:
        with np.load(p) as d:
            f146s.append(np.ascontiguousarray(d["F146"]))
            f087s.append(np.ascontiguousarray(d["F087"]))
            f213s.append(np.ascontiguousarray(d["F213"]))
            press.append(np.ascontiguousarray(d["present"], dtype=np.bool_))
            labs.append(np.ascontiguousarray(d["label"], dtype=np.int64))
    return (
        np.concatenate(f146s, axis=0),
        np.concatenate(f087s, axis=0),
        np.concatenate(f213s, axis=0),
        np.concatenate(press, axis=0),
        np.concatenate(labs, axis=0),
    )


def _compute_class_counts(paths: Sequence[Path]) -> np.ndarray:
    """Fast scan of label histograms across training shards (reads only tiny `label.npy`)."""
    counts = np.zeros(N_CLASSES_V2, dtype=np.int64)
    for p in paths:
        with np.load(p) as d:
            counts += np.bincount(d["label"].astype(np.int64), minlength=N_CLASSES_V2)
    return counts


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


def _evaluate_shards(
    model: BinMLv6,
    shard_paths: Sequence[Path],
    device: torch.device,
    batch_size: int,
    amp_dtype: Optional[torch.dtype],
    eval_chunk_shards: int = 2,
    return_pooled: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, float]:
    """Stream-evaluate `model` over `shard_paths` with bounded RAM (< 500 MB)."""
    model.eval()
    lgs_all: List[np.ndarray] = []
    pls_all: List[np.ndarray] = []
    ys_all: List[np.ndarray] = []
    ln_loss_sum = 0.0
    n_total = 0

    amp_enabled = amp_dtype is not None and device.type in ("mps", "cuda")
    eval_bs = max(batch_size, 256)

    with torch.inference_mode():
        for s0 in range(0, len(shard_paths), eval_chunk_shards):
            f146, f087, f213, pres, lab = _load_shard_chunk(shard_paths[s0:s0 + eval_chunk_shards])
            for i in range(0, lab.size, eval_bs):
                j = min(lab.size, i + eval_bs)
                feats = {
                    "F146": torch.from_numpy(f146[i:j]).to(device, dtype=torch.float32),
                    "F087": torch.from_numpy(f087[i:j]).to(device, dtype=torch.float32),
                    "F213": torch.from_numpy(f213[i:j]).to(device, dtype=torch.float32),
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
                ln_loss = model.logit_norm_loss(lg_f32, yt)
                ln_loss_sum += float(ln_loss.item()) * (j - i)
                n_total += (j - i)
                lgs_all.append(lg_f32.cpu().numpy())
            ys_all.append(lab)
            del f146, f087, f213, pres, lab
    _clear_device_cache(device)

    logits_np = np.concatenate(lgs_all, axis=0)
    labels_np = np.concatenate(ys_all, axis=0)
    pooled_np = np.concatenate(pls_all, axis=0) if return_pooled else None
    return logits_np, pooled_np, labels_np, ln_loss_sum / max(n_total, 1)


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
) -> List[str]:
    """Generate publication-ready confusion matrix, training curves, and calibration plots."""
    saved: List[str] = []
    try:
        import matplotlib
        matplotlib.use("Agg")
        import matplotlib.pyplot as plt
    except Exception:
        return saved

    # 1. Normalized 10x10 Confusion Matrix on Untouched Test Split
    preds = test_probs.argmax(axis=1)
    cm = np.zeros((N_CLASSES_V2, N_CLASSES_V2), dtype=np.int64)
    for t_i, p_i in zip(test_y, preds):
        cm[int(t_i), int(p_i)] += 1
    row_sums = np.maximum(cm.sum(axis=1, keepdims=True), 1)
    cm_norm = cm / row_sums

    fig, ax = plt.subplots(figsize=(10.5, 8.8), dpi=160)
    im = ax.imshow(cm_norm, cmap="Blues", vmin=0.0, vmax=1.0)
    ax.set_xticks(range(N_CLASSES_V2))
    ax.set_yticks(range(N_CLASSES_V2))
    ax.set_xticklabels(CLASS_NAMES_V2, rotation=38, ha="right", fontsize=9)
    ax.set_yticklabels(CLASS_NAMES_V2, fontsize=9)
    ax.set_xlabel("Predicted Class", fontsize=11)
    ax.set_ylabel("True Class", fontsize=11)
    ax.set_title(
        f"BinML v2.1 (BinMLv6) — Untouched Test Split Confusion Matrix (N={test_y.size:,})",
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

    # 2. Training Curves
    if history:
        eps = [h["epoch"] for h in history]
        tr_l = [h["train_loss"] for h in history]
        va_l = [h["val_loss"] for h in history]
        va_f1 = [h["val_macro_f1"] for h in history]
        va_acc = [h["val_acc"] for h in history]

        fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(11.5, 4.4), dpi=150)
        ax1.plot(eps, tr_l, "o-", label="Train LogitNorm Loss")
        ax1.plot(eps, va_l, "s-", label="Val LogitNorm Loss")
        ax1.set_xlabel("Epoch")
        ax1.set_ylabel("Loss")
        ax1.set_title("Loss Trajectory")
        ax1.grid(alpha=0.25)
        ax1.legend()

        ax2.plot(eps, va_f1, "o-", label="Val 10-Class Macro-F1", color="#2563eb")
        ax2.plot(eps, va_acc, "s--", label="Val Top-1 Accuracy", color="#059669")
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

    # 3. Calibration Reliability Diagram (Before vs After on Untouched Test Split)
    fig, ax = plt.subplots(figsize=(6.2, 5.6), dpi=150)
    edges = np.linspace(0.0, 1.0, 16)
    for label_txt, probs, style in [
        ("Raw Logits (before)", test_raw_probs, "s--"),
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


def run_training(args: argparse.Namespace) -> Dict[str, Any]:
    shard_dir = Path(args.shard_dir)
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)

    all_shards = sorted(shard_dir.glob("*.npz"))
    if args.max_shards > 0:
        all_shards = all_shards[:args.max_shards]
    if len(all_shards) < 3:
        raise RuntimeError(f"Need at least 3 shards in {shard_dir}, found {len(all_shards)}")

    n_test = max(1, min(args.test_shards, max(1, len(all_shards) // 8)))
    n_val = max(1, min(args.val_shards, max(1, (len(all_shards) - n_test) // 6)))
    tr_shards = all_shards[: len(all_shards) - n_val - n_test]
    va_shards = all_shards[len(all_shards) - n_val - n_test : len(all_shards) - n_test]
    te_shards = all_shards[len(all_shards) - n_test :]

    device = _resolve_device(args.device)
    amp_dtype: Optional[torch.dtype] = None
    if args.precision == "bf16" and device.type in ("mps", "cuda"):
        amp_dtype = torch.bfloat16
    elif args.precision == "fp16" and device.type in ("mps", "cuda"):
        amp_dtype = torch.float16

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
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

    # Exact train-only inverse-sqrt class weights (no val/test leakage!)
    tr_counts = _compute_class_counts(tr_shards)
    n_train_events = int(tr_counts.sum())
    cw = np.where(tr_counts > 0, (tr_counts.sum() / np.maximum(tr_counts, 1.0)) ** 0.5, 1.0)
    cw = cw / cw.mean()
    class_weights = torch.tensor(cw, dtype=torch.float32, device=device)

    steps_per_epoch = max(1, math.ceil(n_train_events / args.batch_size))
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

    start_epoch = 1
    start_chunk = 0
    global_step = 0
    best_macro_f1 = -1.0
    best_val_loss = float("inf")
    history: List[Dict[str, Any]] = []
    epoch_shard_order: Optional[List[int]] = None

    if args.resume and resume_path.is_file():
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model"])
        opt.load_state_dict(ckpt["optimizer"])
        sched.load_state_dict(ckpt["scheduler"])
        start_epoch = int(ckpt["epoch"])
        start_chunk = int(ckpt["next_chunk"])
        global_step = int(ckpt["global_step"])
        best_macro_f1 = float(ckpt["best_macro_f1"])
        best_val_loss = float(ckpt["best_val_loss"])
        history = list(ckpt.get("history", []))
        epoch_shard_order = ckpt.get("epoch_shard_order")
        print(
            f"[RESUME] Loaded {resume_path}: epoch={start_epoch}, next_chunk={start_chunk}, "
            f"global_step={global_step}, best_macro_f1={best_macro_f1:.4f}",
            flush=True,
        )

    git_sha = _git_head()
    print(
        f"=== BinML v2.1 Local SSD Trainer ===\n"
        f"  git={git_sha} | device={device} | precision={args.precision} | seed={args.seed}\n"
        f"  model: BinMLv6(d={cfg.d_model}, L={cfg.n_layers}, stride={cfg.f146_stride}, "
        f"tok={sum(model.n_tokens.values()) + cfg.n_prior_tokens}, params={model.n_params():,})\n"
        f"  shards: train={len(tr_shards)} ({n_train_events:,} ev), val={len(va_shards)}, test={len(te_shards)}\n"
        f"  train class counts: {dict(zip(CLASS_NAMES_V2, tr_counts.tolist()))}\n"
        f"  epochs={args.epochs} | bs={args.batch_size} | lr={args.lr} | chunk={args.shards_per_chunk} shards\n"
        f"  out_dir={out_dir}",
        flush=True,
    )

    t_run0 = time.perf_counter()
    amp_enabled = amp_dtype is not None and device.type in ("mps", "cuda")

    for ep in range(start_epoch, args.epochs + 1):
        ep_t0 = time.perf_counter()
        rng = np.random.default_rng(args.seed * 10007 + ep)
        if epoch_shard_order is not None and ep == start_epoch and start_chunk > 0:
            order_idx = epoch_shard_order
        else:
            order_idx = rng.permutation(len(tr_shards)).tolist()
            start_chunk = 0
        perm_shards = [tr_shards[i] for i in order_idx]
        chunks = [
            perm_shards[s0 : s0 + args.shards_per_chunk]
            for s0 in range(0, len(perm_shards), args.shards_per_chunk)
        ]

        model.train()
        tr_loss_sum = 0.0
        tr_n = 0

        # Async 1-thread SSD prefetcher hides `.npz` decompression behind MPS compute
        with ThreadPoolExecutor(max_workers=1) as pool:
            fut = pool.submit(_load_shard_chunk, chunks[start_chunk]) if start_chunk < len(chunks) else None
            for c_idx in range(start_chunk, len(chunks)):
                assert fut is not None
                f146, f087, f213, pres, lab = fut.result()
                if c_idx + 1 < len(chunks):
                    fut = pool.submit(_load_shard_chunk, chunks[c_idx + 1])
                else:
                    fut = None

                chunk_t0 = time.perf_counter()
                ev_order = rng.permutation(lab.size)
                c_loss_sum = 0.0
                c_n = 0
                for i in range(0, lab.size, args.batch_size):
                    idx = ev_order[i : i + args.batch_size]
                    feats = {
                        "F146": torch.from_numpy(f146[idx]).to(device, dtype=torch.float32),
                        "F087": torch.from_numpy(f087[idx]).to(device, dtype=torch.float32),
                        "F213": torch.from_numpy(f213[idx]).to(device, dtype=torch.float32),
                    }
                    pr = torch.from_numpy(pres[idx]).to(device)
                    # 20% random colour-band dropout forces F146-only robustness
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
                    yt = torch.from_numpy(lab[idx]).to(device)

                    opt.zero_grad(set_to_none=True)
                    if amp_enabled:
                        with torch.amp.autocast(device.type, dtype=amp_dtype):
                            lg = model(feats, pmap)
                    else:
                        lg = model(feats, pmap)
                    # Always compute LogitNorm CE in fp32 for numerical stability
                    loss = model.logit_norm_loss(lg.float(), yt, class_weights=class_weights)
                    loss.backward()
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    opt.step()
                    sched.step()
                    global_step += 1

                    bs_now = int(yt.size(0))
                    c_loss_sum += float(loss.item()) * bs_now
                    c_n += bs_now

                tr_loss_sum += c_loss_sum
                tr_n += c_n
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
                    _atomic_torch_save(
                        {
                            "model": {k: v.cpu() for k, v in model.state_dict().items()},
                            "optimizer": opt.state_dict(),
                            "scheduler": sched.state_dict(),
                            "epoch": ep,
                            "next_chunk": c_idx + 1,
                            "global_step": global_step,
                            "best_macro_f1": best_macro_f1,
                            "best_val_loss": best_val_loss,
                            "history": history,
                            "epoch_shard_order": order_idx,
                            "config": cfg.__dict__,
                        },
                        resume_path,
                    )

        # Validation evaluation (strictly disjoint `va_shards`)
        val_lg, _, val_y, val_ln_loss = _evaluate_shards(
            model, va_shards, device, args.batch_size, amp_dtype, return_pooled=False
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
            "ev_per_sec": round(tr_n / max(ep_sec, 1e-6), 1),
            "per_class_f1": {k: v["f1"] for k, v in val_pc.items()},
        }
        history.append(row)
        with open(progress_log, "a") as fp:
            fp.write(json.dumps(row) + "\n")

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
        print(f"   Per-class Val F1: {f1_str}", flush=True)

        if improved:
            best_macro_f1 = val_macro_f1
            best_val_loss = val_ln_loss
            _atomic_torch_save(
                {"model": {k: v.cpu() for k, v in model.state_dict().items()}, "epoch": ep, "val_macro_f1": best_macro_f1},
                best_path,
            )

        # Save end-of-epoch resumable checkpoint pointing to ep + 1, chunk 0
        epoch_shard_order = None
        start_chunk = 0
        _atomic_torch_save(
            {
                "model": {k: v.cpu() for k, v in model.state_dict().items()},
                "optimizer": opt.state_dict(),
                "scheduler": sched.state_dict(),
                "epoch": ep + 1,
                "next_chunk": 0,
                "global_step": global_step,
                "best_macro_f1": best_macro_f1,
                "best_val_loss": best_val_loss,
                "history": history,
                "epoch_shard_order": None,
                "config": cfg.__dict__,
            },
            resume_path,
        )

    # Load best weights for post-hoc calibration (fit on Val) + final untouched Test evaluation!
    if best_path.is_file():
        best_blob = torch.load(best_path, map_location="cpu", weights_only=False)
        model.load_state_dict(best_blob["model"])
        best_epoch = int(best_blob.get("epoch", args.epochs))
    else:
        best_epoch = args.epochs
    model.to(device)

    print(f"\n=== Post-Hoc Calibration on Val ({len(va_shards)} shards) ===", flush=True)
    val_lg, val_pl, val_y, _ = _evaluate_shards(
        model, va_shards, device, args.batch_size, amp_dtype, return_pooled=True
    )
    assert val_pl is not None
    cal = fit_temperature_and_bias(val_lg, val_y)
    val_probs = cal.apply(val_lg)
    maha = fit_mahalanobis_ood(val_pl, val_y, n_classes=N_CLASSES_V2)
    conf_q95 = fit_mondrian_conformal(val_probs, val_y, n_classes=N_CLASSES_V2, alpha=0.05)

    print(f"=== Strictly Untouched Test Evaluation ({len(te_shards)} shards) ===", flush=True)
    test_lg, test_pl, test_y, test_ln_loss = _evaluate_shards(
        model, te_shards, device, args.batch_size, amp_dtype, return_pooled=True
    )
    assert test_pl is not None

    # Raw softmax vs Temperature+Bias calibrated softmax on untouched Test
    z_shift = test_lg - test_lg.max(axis=1, keepdims=True)
    test_raw_probs = np.exp(z_shift) / np.exp(z_shift).sum(axis=1, keepdims=True)
    test_probs = cal.apply(test_lg)

    test_ece_before = expected_calibration_error(test_raw_probs, test_y)
    test_ece_after = expected_calibration_error(test_probs, test_y)
    test_preds = test_probs.argmax(axis=1)
    test_pc, test_macro_f1, test_acc = _per_class_metrics(test_preds, test_y)

    # Empirical 95% Mondrian Conformal coverage & mean set size on untouched Test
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

    # Empirical Mahalanobis ID FPR at Val-calibrated 95th and 99th thresholds
    test_maha_d = maha.score(test_pl)
    test_maha_fpr95 = float((test_maha_d > maha.threshold_95).mean())
    test_maha_fpr99 = float((test_maha_d > maha.threshold_99).mean())

    plots = _save_diagnostic_plots(out_dir, history, test_probs, test_raw_probs, test_y)

    final_ckpt_path = out_dir / f"binml_v21_s{args.seed}.pt"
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
            "conformal_q95": conf_q95.astype(np.float32),
            "metadata": {
                "git_commit": git_sha,
                "seed": args.seed,
                "best_epoch": best_epoch,
                "device": str(device),
                "precision": args.precision,
                "train_shards": [p.name for p in tr_shards],
                "val_shards": [p.name for p in va_shards],
                "test_shards": [p.name for p in te_shards],
                "n_train_events": n_train_events,
                "n_val_events": int(val_y.size),
                "n_test_events": int(test_y.size),
            },
            "per_class_test": test_pc,
            "history": history,
        },
        final_ckpt_path,
    )

    summary = {
        "checkpoint": str(final_ckpt_path),
        "git_commit": git_sha,
        "seed": args.seed,
        "best_epoch": best_epoch,
        "n_params": model.n_params(),
        "config": cfg.__dict__,
        "split": {
            "n_train_shards": len(tr_shards),
            "n_val_shards": len(va_shards),
            "n_test_shards": len(te_shards),
            "n_train_events": n_train_events,
            "n_val_events": int(val_y.size),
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
            "per_class": test_pc,
        },
        "plots": plots,
        "elapsed_s": round(time.perf_counter() - t_run0, 1),
    }
    summary_path = out_dir / f"binml_v21_s{args.seed}_summary.json"
    summary_path.write_text(json.dumps(summary, indent=2))
    print(f"\n=== TRAINING & TEST EVALUATION COMPLETE ({summary['elapsed_s']}s) ===", flush=True)
    print(json.dumps(summary["test_metrics"], indent=2), flush=True)
    print(f"Saved final checkpoint -> {final_ckpt_path}", flush=True)
    print(f"Saved full summary     -> {summary_path}", flush=True)
    return summary


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Resumable local SSD trainer for 10-class BinML v2.1 (BinMLv6).")
    ap.add_argument("--shard-dir", required=True, help="Directory containing binml_v2_shard_*.npz files")
    ap.add_argument("--out-dir", required=True, help="Output directory for checkpoints, logs, and plots")
    ap.add_argument("--max-shards", type=int, default=0, help="Optional cap on number of shards (0 = all)")
    ap.add_argument("--val-shards", type=int, default=8, help="Disjoint shards held out for validation + calibration")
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
    # Architecture knobs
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
    # Logging & resumability
    ap.add_argument("--log-every-chunks", type=int, default=4)
    ap.add_argument("--save-every-chunks", type=int, default=8)
    ap.add_argument("--resume", action="store_true", help="Resume from latest_resume.pt if present")
    return ap


if __name__ == "__main__":
    run_training(build_parser().parse_args())
