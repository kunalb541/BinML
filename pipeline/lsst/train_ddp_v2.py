"""Pure-PyTorch Multi-GPU DDP + 100% HBM3 GPU-resident trainer for `BinML-LSST v2` (ELAsTiCC v2).

Kept strictly free of `modal` imports so `torch.multiprocessing.spawn` child processes NEVER
re-import Modal App definitions, and so 2-rank DDP + atomic resume can be directly unit-tested
locally on CPU (`gloo`) as well as run at full speed on `H100:2` (`nccl`, 80 GB HBM3)!
"""
from __future__ import annotations

import copy
import gc
import math
import os
from pathlib import Path
import random
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
import torch.distributed as dist
from torch.nn.parallel import DistributedDataParallel as DDP

from pipeline.lsst.classes_lsst_v2 import CLASS_NAMES_LSST_V2, N_CLASSES_LSST_V2
from pipeline.lsst.metrics_lsst import apply_bayes_prior_shift, fit_lsst_base_calibration
from pipeline.lsst.model_lsst_v2 import (
    apply_lsst_v2_train_augmentations,
    build_binml_lsst_v2,
    default_lsst_v2_model_kwargs,
    hierarchical_elasticc2_loss,
)
from pipeline.v2.calibrate import _softmax_np, expected_calibration_error


def load_v2_split_arrays(shard_root: Path, split: str) -> Dict[str, np.ndarray]:
    files = sorted((shard_root / split).glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No .npz shards in {shard_root / split}")
    parts: Dict[str, List[np.ndarray]] = {
        k: [] for k in ("obs_feats", "times", "bands", "valid", "meta", "band_stats", "label", "gentype")
    }
    for f in files:
        with np.load(str(f)) as d:
            for k in parts:
                parts[k].append(d[k])
    return {k: np.concatenate(v, axis=0) for k, v in parts.items()}


def classification_summary_v2(
    probs: np.ndarray,
    y_true: np.ndarray,
    class_names: Sequence[str],
    *,
    conformal_q95: Optional[np.ndarray] = None,
    maha_scores: Optional[np.ndarray] = None,
    maha_thrs: Optional[Tuple[float, float]] = None,
) -> Dict[str, Any]:
    p = np.asarray(probs, dtype=np.float64)
    y = np.asarray(y_true, dtype=np.int64)
    k = len(class_names)
    pred = np.argmax(p, axis=1)
    acc = float(np.mean(pred == y))

    per_class: Dict[str, Dict[str, Any]] = {}
    f1s: List[float] = []
    bal_lls: List[float] = []
    eps = 1e-12
    for c in range(k):
        m = (y == c)
        cnt = int(m.sum())
        if cnt == 0:
            continue
        tp = int(np.sum((pred == c) & m))
        fp = int(np.sum((pred == c) & (~m)))
        fn = int(np.sum((pred != c) & m))
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = (2.0 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        ll_c = float(-np.mean(np.log(np.clip(p[m, c], eps, 1.0))))
        f1s.append(f1)
        bal_lls.append(ll_c)
        per_class[class_names[c]] = {
            "n": cnt,
            "precision": round(prec, 4),
            "recall": round(rec, 4),
            "f1": round(f1, 4),
            "logloss": round(ll_c, 4),
        }

    out: Dict[str, Any] = {
        "n_events": int(y.size),
        "accuracy": round(acc, 5),
        "macro_f1": round(float(np.mean(f1s)) if f1s else 0.0, 5),
        "balanced_logloss": round(float(np.mean(bal_lls)) if bal_lls else 0.0, 5),
        "ece": round(float(expected_calibration_error(p, y)), 5),
        "per_class": per_class,
    }
    if conformal_q95 is not None:
        q = np.asarray(conformal_q95, dtype=np.float64)
        inc = (1.0 - p) <= q[None, :]
        cov = float(np.mean(inc[np.arange(y.size), y]))
        avg_sz = float(np.mean(inc.sum(axis=1)))
        n_inf = int(np.sum(~np.isfinite(q)))
        out["mondrian_95"] = {
            "overall_coverage": round(cov, 5),
            "avg_set_size": round(avg_sz, 3),
            "n_inf_quantiles": n_inf,
        }
    if maha_scores is not None and maha_thrs is not None:
        ms = np.asarray(maha_scores, dtype=np.float64)
        out["maha_id_fpr95"] = round(float(np.mean(ms > float(maha_thrs[0]))), 5)
        out["maha_id_fpr99"] = round(float(np.mean(ms > float(maha_thrs[1]))), 5)
    return out


def eval_gpu_tensors(
    model: Any,
    gpu_data: Dict[str, torch.Tensor],
    *,
    batch_size: int = 1024,
) -> np.ndarray:
    """Fast zero-transfer GPU-resident logits evaluation (used for parallel DDP val_select)."""
    model.eval()
    n = int(gpu_data["obs_feats"].shape[0])
    if n == 0:
        return np.zeros((0, N_CLASSES_LSST_V2), dtype=np.float32)
    lgs: List[np.ndarray] = []
    use_amp = gpu_data["obs_feats"].device.type == "cuda"
    with torch.no_grad():
        for i in range(0, n, batch_size):
            obs = gpu_data["obs_feats"][i : i + batch_size].float()
            tms = gpu_data["times"][i : i + batch_size]
            bds = gpu_data["bands"][i : i + batch_size].long()
            vld = gpu_data["valid"][i : i + batch_size]
            mt = gpu_data["meta"][i : i + batch_size]
            bs = gpu_data["band_stats"][i : i + batch_size].float()
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp):
                lg = model(obs, tms, bds, vld, mt, bs)
            lgs.append(lg.float().cpu().numpy())
    return np.concatenate(lgs, axis=0)


def ddp_train_v2_worker(
    rank: int,
    world_size: int,
    master_port: int,
    seed: int,
    epochs: int,
    batch_size: int,
    lr: float,
    weight_decay: float,
    sample_alpha: float,
    shard_root: str,
    ckpt_dir_str: str,
    overwrite: bool,
    model_overrides: Optional[Dict[str, Any]] = None,
) -> None:
    """Multi-GPU NCCL (or CPU Gloo) DDP worker with 100% HBM3 GPU-resident dataset & exact Epoch resume."""
    use_ddp = world_size > 1
    use_cuda = torch.cuda.is_available() and (torch.cuda.device_count() >= world_size)
    if use_ddp:
        os.environ["MASTER_ADDR"] = "127.0.0.1"
        os.environ["MASTER_PORT"] = str(master_port)
        backend = "nccl" if use_cuda else "gloo"
        dist.init_process_group(backend=backend, rank=rank, world_size=world_size)
        if use_cuda:
            torch.cuda.set_device(rank)
            device = torch.device(f"cuda:{rank}")
        else:
            device = torch.device("cpu")
    else:
        device = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

    torch.manual_seed(seed * 10007 + rank * 1009)
    if device.type == "cuda":
        torch.cuda.manual_seed(seed * 10007 + rank * 1009)
        torch.backends.cuda.matmul.allow_tf32 = True
        torch.backends.cudnn.allow_tf32 = True
    np.random.seed(seed * 10007)
    random.seed(seed * 10007)

    sroot = Path(shard_root)
    ckpt_dir = Path(ckpt_dir_str)
    resume_path = ckpt_dir / f"latest_resume_v2_s{seed}.pt"

    # Staggered host-RAM load -> 100% GPU HBM3 upload (peak host RAM ~20 GB << 64 GiB; VRAM ~11 GB << 80 GB!)
    t_load = time.time()
    tr_gpu: Dict[str, torch.Tensor] = {}
    vs_gpu: Dict[str, torch.Tensor] = {}
    tr_counts = np.zeros(N_CLASSES_LSST_V2, dtype=np.float64)
    vs_counts = np.zeros(N_CLASSES_LSST_V2, dtype=np.float64)
    vs_labels_all: Optional[np.ndarray] = None
    tr_labels_cpu: Optional[np.ndarray] = None
    n_tr = 0

    for r_turn in range(world_size):
        if rank == r_turn:
            tr_cpu = load_v2_split_arrays(sroot, "train")
            n_tr = int(tr_cpu["label"].shape[0])
            tr_labels_cpu = tr_cpu["label"].copy()
            tr_counts = np.bincount(tr_labels_cpu, minlength=N_CLASSES_LSST_V2).astype(np.float64)
            tr_gpu = {
                "obs_feats": torch.from_numpy(tr_cpu["obs_feats"]).to(device),   # fp16 (~7.5 GB)
                "times": torch.from_numpy(tr_cpu["times"]).to(device),           # fp32 (~1.7 GB)
                "bands": torch.from_numpy(tr_cpu["bands"]).to(device),           # int8 (~0.4 GB)
                "valid": torch.from_numpy(tr_cpu["valid"]).to(device),           # bool (~0.4 GB)
                "meta": torch.from_numpy(tr_cpu["meta"]).to(device),             # fp32 (~0.06 GB)
                "band_stats": torch.from_numpy(tr_cpu["band_stats"]).to(device), # fp16 (~0.06 GB)
                "label": torch.from_numpy(tr_cpu["label"]).to(device),           # int64 (~0.01 GB)
            }
            del tr_cpu
            gc.collect()

            vs_cpu = load_v2_split_arrays(sroot, "val_select")
            n_vs = int(vs_cpu["label"].shape[0])
            vs_counts = np.bincount(vs_cpu["label"], minlength=N_CLASSES_LSST_V2).astype(np.float64)
            if rank == 0:
                vs_labels_all = vs_cpu["label"].copy()
            idx_splits = np.array_split(np.arange(n_vs), world_size)
            my_idx = idx_splits[rank]
            lo_vs = int(my_idx[0]) if my_idx.size > 0 else 0
            hi_vs = int(my_idx[-1]) + 1 if my_idx.size > 0 else 0
            vs_gpu = {
                "obs_feats": torch.from_numpy(vs_cpu["obs_feats"][lo_vs:hi_vs]).to(device),
                "times": torch.from_numpy(vs_cpu["times"][lo_vs:hi_vs]).to(device),
                "bands": torch.from_numpy(vs_cpu["bands"][lo_vs:hi_vs]).to(device),
                "valid": torch.from_numpy(vs_cpu["valid"][lo_vs:hi_vs]).to(device),
                "meta": torch.from_numpy(vs_cpu["meta"][lo_vs:hi_vs]).to(device),
                "band_stats": torch.from_numpy(vs_cpu["band_stats"][lo_vs:hi_vs]).to(device),
            }
            del vs_cpu
            gc.collect()
            if rank == 0:
                print(
                    f"[LSST-v2 s{seed}] Rank 0 uploaded train={n_tr:,} (~10.1 GB) + val_shard={hi_vs - lo_vs:,} "
                    f"to {device} HBM3 in {time.time() - t_load:.1f}s (world_size={world_size})",
                    flush=True,
                )
        if use_ddp:
            dist.barrier()

    assert tr_labels_cpu is not None
    sky_prior = (tr_counts + vs_counts) / np.maximum((tr_counts + vs_counts).sum(), 1.0)
    bal_prior = np.full(N_CLASSES_LSST_V2, 1.0 / N_CLASSES_LSST_V2, dtype=np.float64)
    class_target_mass = np.power(np.maximum(tr_counts, 1.0), float(sample_alpha))
    train_eff_prior = class_target_mass / class_target_mass.sum()
    per_class_w = train_eff_prior / np.maximum(tr_counts, 1.0)
    sample_weights = per_class_w[tr_labels_cpu]
    sample_weights = sample_weights / sample_weights.sum()
    del tr_labels_cpu

    model_kwargs = default_lsst_v2_model_kwargs()
    if model_overrides:
        model_kwargs.update(model_overrides)
    base_model = build_binml_lsst_v2(**model_kwargs).to(device)
    ema_model = copy.deepcopy(base_model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    if batch_size % world_size != 0:
        raise ValueError(f"Global batch_size={batch_size} must be divisible by world_size={world_size}")
    local_bs = batch_size // world_size
    steps_per_epoch = max(1, n_tr // batch_size)
    total_steps = epochs * steps_per_epoch
    warmup_steps = steps_per_epoch

    opt = torch.optim.AdamW(base_model.parameters(), lr=lr, weight_decay=weight_decay)

    def _lr_mult(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(max(warmup_steps, 1))
        prog = (step - warmup_steps) / float(max(total_steps - warmup_steps, 1))
        return 0.015 + 0.985 * 0.5 * (1.0 + math.cos(math.pi * min(1.0, max(0.0, prog))))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, lr_lambda=_lr_mult)
    start_epoch = 1
    best_score = -1e9
    best_state = None
    history: List[Dict[str, Any]] = []
    config_fp = {"seed": seed, "epochs": epochs, "batch_size": batch_size, "lr": lr, "alpha": sample_alpha, "model": model_kwargs}
    rng = np.random.default_rng(seed * 99991)

    if resume_path.is_file() and not overwrite:
        ck = torch.load(str(resume_path), map_location="cpu", weights_only=False)
        if ck.get("config_fp") == config_fp:
            base_model.load_state_dict(ck["model_state"])
            ema_model.load_state_dict(ck["ema_state"])
            opt.load_state_dict(ck["opt_state"])
            sched.load_state_dict(ck["sched_state"])
            start_epoch = int(ck["epoch"]) + 1
            best_score = float(ck["best_score"])
            best_state = ck["best_state"]
            history = list(ck.get("history", []))
            if "rng_bitgen" in ck:
                rng.bit_generator.state = ck["rng_bitgen"]
            if rank == 0:
                if "rng_cpu" in ck:
                    torch.set_rng_state(ck["rng_cpu"])
                print(
                    f"[LSST-v2 s{seed}] Resumed cleanly on {world_size}x {device.type.upper()} at epoch {start_epoch}/{epochs} "
                    f"(best_score={best_score:.4f}, global_bs={batch_size}, local_bs={local_bs})",
                    flush=True,
                )

    if use_ddp:
        for p in base_model.parameters():
            dist.broadcast(p.data, src=0)
        for p in ema_model.parameters():
            dist.broadcast(p.data, src=0)
        ddp_kwargs: Dict[str, Any] = {"broadcast_buffers": False}
        if use_cuda:
            ddp_kwargs.update({"device_ids": [rank], "output_device": rank})
        ddp_model: Any = DDP(base_model, **ddp_kwargs)
    else:
        ddp_model = base_model

    ema_params = list(ema_model.parameters())
    cur_params = list(base_model.parameters())
    ema_decay = 0.999

    for ep in range(start_epoch, epochs + 1):
        ep_t0 = time.time()
        ddp_model.train()
        idx_ep = rng.choice(n_tr, size=steps_per_epoch * batch_size, replace=True, p=sample_weights)
        idx_local = torch.from_numpy(
            idx_ep.reshape(steps_per_epoch, world_size, local_bs)[:, rank, :].copy()
        ).to(device, dtype=torch.long)
        loss_accum = torch.zeros((), device=device, dtype=torch.float32)

        for step_i in range(steps_per_epoch):
            bidx_gpu = idx_local[step_i]
            obs = tr_gpu["obs_feats"].index_select(0, bidx_gpu).float()
            tms = tr_gpu["times"].index_select(0, bidx_gpu)
            bds = tr_gpu["bands"].index_select(0, bidx_gpu).long()
            vld = tr_gpu["valid"].index_select(0, bidx_gpu)
            mt = tr_gpu["meta"].index_select(0, bidx_gpu)
            bs = tr_gpu["band_stats"].index_select(0, bidx_gpu).float()
            y = tr_gpu["label"].index_select(0, bidx_gpu)

            obs, tms, bds, vld, mt, bs = apply_lsst_v2_train_augmentations(obs, tms, bds, vld, mt, bs)

            opt.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                lg = ddp_model(obs, tms, bds, vld, mt, bs)
                loss = hierarchical_elasticc2_loss(lg, y, label_smoothing=0.0, w_broad=0.20, w_top=0.10)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(base_model.parameters(), 1.0)
            opt.step()
            sched.step()
            loss_accum += loss.detach()

            with torch.no_grad():
                torch._foreach_mul_(ema_params, ema_decay)
                torch._foreach_add_(ema_params, cur_params, alpha=1.0 - ema_decay)

        if use_ddp:
            dist.all_reduce(loss_accum, op=dist.ReduceOp.SUM)
            loss_accum /= float(world_size)

        local_vs_lg = eval_gpu_tensors(ema_model, vs_gpu, batch_size=1024)
        if use_ddp:
            gathered: List[Any] = [None for _ in range(world_size)]
            dist.all_gather_object(gathered, local_vs_lg)
            vs_lg = np.concatenate(gathered, axis=0) if rank == 0 else None
        else:
            vs_lg = local_vs_lg

        if rank == 0:
            assert vs_lg is not None and vs_labels_all is not None
            cal_ep = fit_lsst_base_calibration(vs_lg, vs_labels_all, train_eff_prior, normalize_logits=True)
            p_vs_sky = _softmax_np(apply_bayes_prior_shift(cal_ep.apply_logits(vs_lg), train_eff_prior, sky_prior))
            p_vs_bal = _softmax_np(apply_bayes_prior_shift(cal_ep.apply_logits(vs_lg), train_eff_prior, bal_prior))
            rep_sky = classification_summary_v2(p_vs_sky, vs_labels_all, CLASS_NAMES_LSST_V2)
            rep_bal = classification_summary_v2(p_vs_bal, vs_labels_all, CLASS_NAMES_LSST_V2)
            sel_score = rep_sky["macro_f1"] - 0.15 * rep_bal["balanced_logloss"]
            if sel_score > best_score:
                best_score = sel_score
                best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}

            ep_rec = {
                "epoch": ep,
                "train_loss": round(float(loss_accum.item()) / steps_per_epoch, 4),
                "val_sky_acc": rep_sky["accuracy"],
                "val_sky_f1": rep_sky["macro_f1"],
                "val_bal_f1": rep_bal["macro_f1"],
                "val_bal_ll": rep_bal["balanced_logloss"],
                "lr": round(float(sched.get_last_lr()[0]), 6),
                "sec": round(time.time() - ep_t0, 1),
            }
            history.append(ep_rec)
            print(
                f"[LSST-v2 s{seed}] ep {ep:02d}/{epochs} | loss={ep_rec['train_loss']:.4f} | "
                f"val_skyAcc={ep_rec['val_sky_acc']:.4f} F1={ep_rec['val_sky_f1']:.4f} | "
                f"balF1={ep_rec['val_bal_f1']:.4f} balLL={ep_rec['val_bal_ll']:.4f} | {ep_rec['sec']}s",
                flush=True,
            )

            if ep % 2 == 0 or ep == epochs:
                tmp_res = resume_path.with_suffix(".pt.tmp")
                torch.save(
                    {
                        "config_fp": config_fp,
                        "epoch": ep,
                        "best_score": best_score,
                        "best_state": best_state,
                        "model_state": base_model.state_dict(),
                        "ema_state": ema_model.state_dict(),
                        "opt_state": opt.state_dict(),
                        "sched_state": sched.state_dict(),
                        "history": history,
                        "rng_cpu": torch.get_rng_state(),
                        "rng_bitgen": rng.bit_generator.state,
                        "rng_cuda": torch.cuda.get_rng_state(rank) if device.type == "cuda" else None,
                    },
                    str(tmp_res),
                )
                tmp_res.replace(resume_path)
        if use_ddp:
            dist.barrier()

    if use_ddp:
        dist.destroy_process_group()
