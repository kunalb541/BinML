#!/usr/bin/env python3
"""Multi-GPU DDP + torch.compile + In-RAM Shard-Partitioned Trainer for BinML v2.2 (BinMLv6).

Built for 4x H100 / 4x A100 Modal runs (launched via `torchrun --nproc_per_node=4`):
  * Reuses the EXACT 4-way disjoint split, train-only inverse-sqrt class weights,
    unit-norm LogitNorm calibration, BLAS 128-D Mahalanobis OOD, float64 95% Mondrian
    Split Conformal, Level-0/1 hierarchical + inverse-keep_prob metrics, and diagnostic
    PNG plotting from `scripts/train_v2_local_ssd.py` (zero logic drift!).
  * Partitions train shards disjointly across ranks (`tr_shards[rank::world_size]`) and
    decompresses each rank's slice ONCE in parallel into a single pre-allocated contiguous
    RAM buffer (~6.3 GiB/rank for 1.44M, ~12 GiB/rank for 2.5M; for 5M use >=192 GiB RAM)
    with ZERO double-buffering and ZERO per-epoch `.npz` zlib overhead!
  * Synchronizes exact per-rank step count via `all_reduce(MIN)` so unequal shard counts
    can NEVER deadlock DDP.
  * Freezes unused Season-1 `prior_proj` so `DDP(..., find_unused_parameters=False)` +
    `torch.compile` + fused CUDA `AdamW` run at peak H100 Tensor Core speed (~65k-90k ev/s).
  * Saves clean unprefixed `BinMLv6` checkpoints (100% compatible with single-GPU/CPU load).
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from datetime import timedelta
import gc
import json
import math
import os
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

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
from pipeline.v2.classes_v2 import BAND_BINS_V6, CLASS_NAMES_V2, IN_CH_V6, N_CLASSES_V2
from pipeline.v2.model_v2 import BinMLv6, ModelConfigV6
from scripts.train_v2_local_ssd import (
    _atomic_torch_save,
    _git_head,
    _hierarchical_test_metrics,
    _per_class_metrics,
    _raw_model_probs,
    _save_diagnostic_plots,
    _scan_shards,
    _split_shards_4way,
)


def _load_shards_parallel_ram(
    paths: Sequence[Path],
    max_workers: int = 4,
    sizes: Optional[Sequence[int]] = None,
) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Decompress `.npz` shards in parallel directly into a SINGLE pre-allocated RAM buffer (no 2x peak!)."""
    if sizes is None:
        _, shard_sizes = _scan_shards(paths)
    else:
        shard_sizes = [int(s) for s in sizes]
        if len(shard_sizes) != len(paths):
            raise ValueError(f"sizes length ({len(shard_sizes)}) != paths length ({len(paths)})")

    offsets: List[int] = []
    n_tot = 0
    for k in shard_sizes:
        offsets.append(n_tot)
        n_tot += k

    f146 = np.empty((n_tot, BAND_BINS_V6["F146"], IN_CH_V6), dtype=np.float16)
    f087 = np.empty((n_tot, BAND_BINS_V6["F087"], IN_CH_V6), dtype=np.float16)
    f213 = np.empty((n_tot, BAND_BINS_V6["F213"], IN_CH_V6), dtype=np.float16)
    pres = np.empty((n_tot, 3), dtype=np.bool_)
    lab = np.empty((n_tot,), dtype=np.int64)

    def _fill_one(item: Tuple[Path, int, int]) -> None:
        p, off, expected_k = item
        with np.load(p) as d:
            alb = np.asarray(d["label"], dtype=np.int64)
            k = int(alb.size)
            if k != expected_k:
                raise RuntimeError(f"Shard {p} size mismatch during load: expected {expected_k}, got {k}")
            f146[off : off + k] = d["F146"]
            f087[off : off + k] = d["F087"]
            f213[off : off + k] = d["F213"]
            pres[off : off + k] = d["present"]
            lab[off : off + k] = alb

    items = list(zip(paths, offsets, shard_sizes))
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, len(paths)))) as pool:
        list(pool.map(_fill_one, items))
    gc.collect()
    return f146, f087, f213, pres, lab


def _eval_in_ram(
    model: BinMLv6,
    data: Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray],
    device: torch.device,
    batch_size: int,
    amp_dtype: Optional[torch.dtype],
    return_pooled: bool = False,
) -> Tuple[np.ndarray, Optional[np.ndarray], np.ndarray, float]:
    """Fast GPU/CPU evaluation over an in-RAM shard split."""
    model.eval()
    f146, f087, f213, pres, lab = data
    lgs_all: List[np.ndarray] = []
    pls_all: List[np.ndarray] = []
    amp_enabled = amp_dtype is not None and device.type == "cuda"
    in_dtype = amp_dtype if amp_enabled else torch.float32
    eval_bs = max(batch_size * 2, 512)
    loss_t = torch.zeros((), dtype=torch.float64, device=device)
    nb = device.type == "cuda"

    with torch.inference_mode():
        for i in range(0, lab.size, eval_bs):
            j = min(lab.size, i + eval_bs)
            feats = {
                "F146": torch.from_numpy(f146[i:j]).to(device, dtype=in_dtype, non_blocking=nb),
                "F087": torch.from_numpy(f087[i:j]).to(device, dtype=in_dtype, non_blocking=nb),
                "F213": torch.from_numpy(f213[i:j]).to(device, dtype=in_dtype, non_blocking=nb),
            }
            pr = torch.from_numpy(pres[i:j]).to(device, non_blocking=nb)
            pmap = {"F146": pr[:, 0], "F087": pr[:, 1], "F213": pr[:, 2]}
            if amp_enabled:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    out = model(feats, pmap, return_pooled=return_pooled)
            else:
                out = model(feats, pmap, return_pooled=return_pooled)
            if return_pooled:
                lg, pl = out
                pls_all.append(pl.float().cpu().numpy())
            else:
                lg = out
            lg_f32 = lg.float()
            yt = torch.from_numpy(lab[i:j]).to(device, non_blocking=nb)
            loss_t = loss_t + model.logit_norm_loss(lg_f32, yt).detach().double() * (j - i)
            lgs_all.append(lg_f32.cpu().numpy())

    val_loss = float(loss_t.item()) / max(lab.size, 1)
    logits_np = np.concatenate(lgs_all, axis=0)
    pooled_np = np.concatenate(pls_all, axis=0) if return_pooled else None
    return logits_np, pooled_np, lab, val_loss


def run_ddp_training(args: argparse.Namespace) -> Optional[Dict[str, Any]]:
    rank = int(os.environ.get("RANK", "0"))
    local_rank = int(os.environ.get("LOCAL_RANK", "0"))
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    is_dist = world_size > 1
    is_main = rank == 0

    if args.device == "cuda" or (args.device == "auto" and torch.cuda.is_available()):
        device = torch.device(f"cuda:{local_rank}")
        torch.cuda.set_device(device)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
        backend = "nccl"
    else:
        device = torch.device("cpu")
        backend = "gloo"

    if is_dist:
        dist.init_process_group(backend=backend, timeout=timedelta(minutes=30))

    amp_dtype: Optional[torch.dtype] = torch.bfloat16 if (args.precision == "bf16" and device.type == "cuda") else None
    amp_enabled = amp_dtype is not None
    in_dtype = amp_dtype if amp_enabled else torch.float32

    # Same base init seed across ranks, distinct per-rank data/dropout seed after DDP init!
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    if device.type == "cuda":
        torch.cuda.manual_seed_all(args.seed)

    shard_dir = Path(args.shard_dir)
    out_dir = Path(args.out_dir)
    if is_main:
        out_dir.mkdir(parents=True, exist_ok=True)
    if is_dist:
        dist.barrier()

    all_shards = sorted(shard_dir.glob("*.npz"))
    if args.max_shards > 0:
        all_shards = all_shards[:args.max_shards]
    tr_shards, vsel_shards, vcal_shards, te_shards = _split_shards_4way(
        all_shards, args.val_shards, args.cal_shards, args.test_shards
    )
    if len(tr_shards) < world_size:
        if is_dist:
            dist.destroy_process_group()
        raise RuntimeError(
            f"Need at least world_size ({world_size}) train shards for DDP, got {len(tr_shards)}"
        )

    # Exact train-only inverse-sqrt class weights & per-shard sizes (identical across all ranks)
    tr_counts, tr_sizes = _scan_shards(tr_shards)
    n_train_events = int(tr_counts.sum())
    cw = np.where(tr_counts > 0, (tr_counts.sum() / np.maximum(tr_counts, 1.0)) ** 0.5, 1.0)
    cw = cw / cw.mean()
    class_weights = torch.tensor(cw, dtype=torch.float32, device=device)

    my_tr_shards = tr_shards[rank::world_size]
    my_tr_sizes = tr_sizes[rank::world_size]

    t_load0 = time.perf_counter()
    f146, f087, f213, pres, lab = _load_shards_parallel_ram(
        my_tr_shards, max_workers=args.load_workers, sizes=my_tr_sizes
    )
    vsel_data = _load_shards_parallel_ram(vsel_shards, max_workers=4) if is_main else None
    t_load = time.perf_counter() - t_load0

    # Equalize per-epoch sample count across ranks so DDP never deadlocks on unequal shard splits
    local_n_t = torch.tensor([lab.size], dtype=torch.int64, device=device)
    if is_dist:
        dist.all_reduce(local_n_t, op=dist.ReduceOp.MIN)
    n_per_rank = int(local_n_t.item())
    # Drop final tiny partial batch if > 1 batch so torch.compile sees static shapes (no recompiles!)
    if n_per_rank >= args.batch_size:
        n_per_rank = (n_per_rank // args.batch_size) * args.batch_size
    steps_per_epoch = max(1, n_per_rank // args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = min(int(steps_per_epoch * args.warmup_epochs), max(1, total_steps // 5))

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
    raw_model = BinMLv6(cfg).to(device)
    # Season-1 training never passes prior_tokens: freeze prior_proj for zero unused DDP params!
    for p in raw_model.prior_proj.parameters():
        p.requires_grad_(False)

    use_compile = (not args.no_compile) and (device.type == "cuda")
    if is_dist:
        ddp_raw: torch.nn.Module = DDP(
            raw_model,
            device_ids=[local_rank] if device.type == "cuda" else None,
            output_device=local_rank if device.type == "cuda" else None,
            find_unused_parameters=False,
        )
    else:
        ddp_raw = raw_model
    # Official PyTorch 2.x order: compile OUTSIDE DDP so DDPOptimizer fuses AllReduce buckets cleanly!
    ddp_model: torch.nn.Module = torch.compile(ddp_raw) if use_compile else ddp_raw

    trainable_params = [p for p in raw_model.parameters() if p.requires_grad]
    opt_kwargs: Dict[str, Any] = {"lr": args.lr, "weight_decay": args.weight_decay}
    if device.type == "cuda":
        opt_kwargs["fused"] = True
    opt = torch.optim.AdamW(trainable_params, **opt_kwargs)

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        progress = float(step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress)))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_lambda)

    # Now diverge RNG per rank for independent data shuffling & dropout masks!
    torch.manual_seed(args.seed * 1009 + rank * 37)
    if device.type == "cuda":
        torch.cuda.manual_seed(args.seed * 1009 + rank * 37)

    git_sha = getattr(args, "git_commit", "") or _git_head()
    ver_tag = args.version_tag
    if is_main:
        gpu_name = torch.cuda.get_device_name(device) if device.type == "cuda" else "cpu"
        print(
            f"=== BinML {ver_tag} Multi-GPU DDP Trainer ({world_size}x {gpu_name}) ===\n"
            f"  git={git_sha} | precision={args.precision} | compile={use_compile} | seed={args.seed}\n"
            f"  model: BinMLv6(d={cfg.d_model}, L={cfg.n_layers}, stride={cfg.f146_stride}, params={raw_model.n_params():,})\n"
            f"  shards: train={len(tr_shards)} ({n_train_events:,} ev, {len(my_tr_shards)}/rank in RAM in {t_load:.1f}s), "
            f"val_select={len(vsel_shards)}, val_cal={len(vcal_shards)}, test={len(te_shards)}\n"
            f"  epochs={args.epochs} | steps/ep={steps_per_epoch} | local_bs={args.batch_size} | "
            f"global_bs={args.batch_size * world_size} | lr={args.lr}\n"
            f"  out_dir={out_dir}",
            flush=True,
        )

    best_path = out_dir / "best_weights.pt"
    progress_log = out_dir / "progress.jsonl"
    best_macro_f1 = -1.0
    best_val_loss = float("inf")
    best_epoch = 1
    history: List[Dict[str, Any]] = []
    t_run0 = time.perf_counter()
    nb = device.type == "cuda"

    for ep in range(1, args.epochs + 1):
        ep_t0 = time.perf_counter()
        rng = np.random.default_rng(args.seed * 10007 + ep * 97 + rank)
        order = rng.permutation(lab.size)[:n_per_rank]

        ddp_model.train()
        tr_loss_t = torch.zeros((), dtype=torch.float64, device=device)
        tr_n_local = 0

        for i in range(0, n_per_rank, args.batch_size):
            idx = order[i : i + args.batch_size]
            feats = {
                "F146": torch.from_numpy(f146[idx]).to(device, dtype=in_dtype, non_blocking=nb),
                "F087": torch.from_numpy(f087[idx]).to(device, dtype=in_dtype, non_blocking=nb),
                "F213": torch.from_numpy(f213[idx]).to(device, dtype=in_dtype, non_blocking=nb),
            }
            pr = torch.from_numpy(pres[idx]).to(device, non_blocking=nb)
            if args.band_dropout > 0.0:
                drop87 = torch.rand(pr.shape[0], device=device) < args.band_dropout
                drop213 = torch.rand(pr.shape[0], device=device) < args.band_dropout
                pmap = {"F146": pr[:, 0], "F087": pr[:, 1] & ~drop87, "F213": pr[:, 2] & ~drop213}
            else:
                pmap = {"F146": pr[:, 0], "F087": pr[:, 1], "F213": pr[:, 2]}
            yt = torch.from_numpy(lab[idx]).to(device, non_blocking=nb)

            opt.zero_grad(set_to_none=True)
            if amp_enabled:
                with torch.amp.autocast("cuda", dtype=amp_dtype):
                    lg = ddp_model(feats, pmap)
            else:
                lg = ddp_model(feats, pmap)
            loss = raw_model.logit_norm_loss(lg.float(), yt, class_weights=class_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(trainable_params, 2.0)
            opt.step()
            sched.step()

            bs_now = int(idx.size)
            tr_loss_t = tr_loss_t + loss.detach().double() * bs_now
            tr_n_local += bs_now

        tr_n_t = torch.tensor(float(tr_n_local), dtype=torch.float64, device=device)
        if is_dist:
            dist.all_reduce(tr_loss_t, op=dist.ReduceOp.SUM)
            dist.all_reduce(tr_n_t, op=dist.ReduceOp.SUM)

        if is_main:
            assert vsel_data is not None
            val_lg, _, val_y, val_ln_loss = _eval_in_ram(
                raw_model, vsel_data, device, args.batch_size, amp_dtype, return_pooled=False
            )
            val_preds = val_lg.argmax(axis=1)
            val_pc, val_macro_f1, val_acc = _per_class_metrics(val_preds, val_y)
            ep_sec = time.perf_counter() - ep_t0
            tr_n_tot = int(tr_n_t.item())
            row = {
                "epoch": ep,
                "train_loss": round(float(tr_loss_t.item()) / max(tr_n_tot, 1), 4),
                "val_loss": round(val_ln_loss, 4),
                "val_acc": round(val_acc, 4),
                "val_macro_f1": round(val_macro_f1, 4),
                "lr": round(float(opt.param_groups[0]["lr"]), 7),
                "sec": round(ep_sec, 1),
                "ev_per_sec": round(tr_n_tot / max(ep_sec, 1e-6), 1),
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
                f"val_macro_f1={row['val_macro_f1']:.4f} | {row['sec']:.1f}s ({row['ev_per_sec']:,.1f} ev/s){tag}",
                flush=True,
            )
            f1_str = " ".join(f"{k[:4]}:{v['f1']:.3f}" for k, v in val_pc.items())
            print(f"   Per-class Val-Select F1: {f1_str}", flush=True)

            if improved:
                best_macro_f1 = val_macro_f1
                best_val_loss = val_ln_loss
                best_epoch = ep
                _atomic_torch_save(
                    {"model": {k: v.cpu() for k, v in raw_model.state_dict().items()}, "epoch": ep, "val_macro_f1": best_macro_f1},
                    best_path,
                )
            tmp_log = progress_log.with_suffix(".jsonl.tmp")
            tmp_log.write_text("".join(json.dumps(h) + "\n" for h in history))
            tmp_log.replace(progress_log)

        if is_dist:
            dist.barrier()

    # Tear down DDP cleanly so non-zero ranks exit immediately while Rank 0 calibrates & tests
    if is_dist:
        dist.destroy_process_group()
    if not is_main:
        return None

    # Free training arrays before loading Val-Cal & Test into RAM
    del f146, f087, f213, pres, lab, opt, ddp_model, ddp_raw
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()

    if best_path.is_file():
        best_blob = torch.load(best_path, map_location="cpu", weights_only=False)
        raw_model.load_state_dict(best_blob["model"])
        best_epoch = int(best_blob.get("epoch", best_epoch))
    raw_model.to(device)

    # Stage 1: Val-Select Temperature+Bias + Mahalanobis fit
    print(f"\n=== Stage 1 Calibration Fit on Val-Select ({len(vsel_shards)} shards) ===", flush=True)
    assert vsel_data is not None
    vsel_lg, vsel_pl, vsel_y, _ = _eval_in_ram(raw_model, vsel_data, device, args.batch_size, amp_dtype, return_pooled=True)
    assert vsel_pl is not None
    cal = fit_temperature_and_bias(
        vsel_lg,
        vsel_y,
        normalize_logits=cfg.use_logit_norm,
        init_temperature=cfg.logit_norm_tau if cfg.use_logit_norm else 1.0,
    )
    maha_fit = fit_mahalanobis_ood(vsel_pl, vsel_y, n_classes=N_CLASSES_V2)
    del vsel_data, vsel_lg, vsel_pl
    gc.collect()

    # Stage 2: Disjoint Val-Cal Conformal & OOD Thresholds
    print(f"=== Stage 2 Disjoint Conformal & OOD Thresholds on Val-Cal ({len(vcal_shards)} shards) ===", flush=True)
    vcal_data = _load_shards_parallel_ram(vcal_shards, max_workers=4)
    vcal_lg, vcal_pl, vcal_y, _ = _eval_in_ram(raw_model, vcal_data, device, args.batch_size, amp_dtype, return_pooled=True)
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
    del vcal_data, vcal_lg, vcal_pl
    gc.collect()

    # Stage 3: Strictly Untouched Test Split Evaluation
    print(f"=== Stage 3 Strictly Untouched Test Evaluation ({len(te_shards)} shards) ===", flush=True)
    te_data = _load_shards_parallel_ram(te_shards, max_workers=4)
    test_lg, test_pl, test_y, test_ln_loss = _eval_in_ram(raw_model, te_data, device, args.batch_size, amp_dtype, return_pooled=True)
    assert test_pl is not None
    del te_data
    gc.collect()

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
            test_cov_per_class[cname] = round(float(np.mean([c in test_sets[i] for i in idx_c])), 4)

    test_maha_d = maha.score(test_pl)
    test_maha_fpr95 = float((test_maha_d > maha.threshold_95).mean())
    test_maha_fpr99 = float((test_maha_d > maha.threshold_99).mean())
    test_hier = _hierarchical_test_metrics(test_probs, test_y, te_shards)

    plots = _save_diagnostic_plots(out_dir, history, test_probs, test_raw_probs, test_y, version_label=ver_tag)

    final_ckpt_path = out_dir / f"binml_{ver_tag}_s{args.seed}.pt"
    _atomic_torch_save(
        {
            "model": {k: v.cpu() for k, v in raw_model.state_dict().items()},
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
                "world_size": world_size,
                "global_batch_size": args.batch_size * world_size,
                "precision": args.precision,
                "compiled": use_compile,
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
        "world_size": world_size,
        "global_batch_size": args.batch_size * world_size,
        "n_params": raw_model.n_params(),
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
    print(f"\n=== {world_size}x DDP TRAINING & TEST EVALUATION COMPLETE ({summary['elapsed_s']}s) ===", flush=True)
    print(json.dumps(summary["test_metrics"], indent=2), flush=True)
    print(f"Saved final checkpoint -> {final_ckpt_path}", flush=True)
    return summary


def build_parser() -> argparse.ArgumentParser:
    ap = argparse.ArgumentParser(description="Multi-GPU DDP + torch.compile trainer for BinML v2.2 (BinMLv6).")
    ap.add_argument("--shard-dir", required=True)
    ap.add_argument("--out-dir", required=True)
    ap.add_argument("--version-tag", default="v22")
    ap.add_argument("--git-commit", default="", help="Optional git SHA override (useful inside remote containers)")
    ap.add_argument("--max-shards", type=int, default=0)
    ap.add_argument("--val-shards", type=int, default=6)
    ap.add_argument("--cal-shards", type=int, default=6)
    ap.add_argument("--test-shards", type=int, default=8)
    ap.add_argument("--epochs", type=int, default=24)
    ap.add_argument("--warmup-epochs", type=float, default=1.0)
    ap.add_argument("--batch-size", type=int, default=256, help="Per-GPU batch size (global = batch_size * world_size)")
    ap.add_argument("--lr", type=float, default=3.0e-3)
    ap.add_argument("--weight-decay", type=float, default=1e-2)
    ap.add_argument("--band-dropout", type=float, default=0.20)
    ap.add_argument("--device", default="auto", choices=["auto", "cuda", "cpu"])
    ap.add_argument("--precision", default="bf16", choices=["bf16", "fp32"])
    ap.add_argument("--no-compile", action="store_true")
    ap.add_argument("--load-workers", type=int, default=4)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--d-model", type=int, default=128)
    ap.add_argument("--n-layers", type=int, default=5)
    ap.add_argument("--n-heads", type=int, default=4)
    ap.add_argument("--dim-ff", type=int, default=0)
    ap.add_argument("--dropout", type=float, default=0.1)
    ap.add_argument("--stem-channels", type=int, default=80)
    ap.add_argument("--f146-stride", type=int, default=4, choices=[4, 8])
    ap.add_argument("--colour-stride", type=int, default=4, choices=[2, 4, 8])
    ap.add_argument("--no-logit-norm", action="store_true")
    ap.add_argument("--logit-norm-tau", type=float, default=0.04)
    return ap


if __name__ == "__main__":
    run_ddp_training(build_parser().parse_args())
