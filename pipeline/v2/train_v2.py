"""GPU / MPS / CPU Training & Post-Hoc Calibration Pipeline for 10-Class BinML v2 (BinMLv6).

Usage (e.g., on an AWS g5.xlarge / g6.xlarge GPU node using expiring credits):
    python -m pipeline.v2.train_v2 \
        --shards "/data/binml_v2_shards/*.npz" \
        --out checkpoints/binml_v2.pt \
        --epochs 30 --batch-size 256 --lr 1.5e-3

Saves a self-contained checkpoint containing:
  * `model` state_dict + `config` (`ModelConfigV6`) + `class_names` (10 classes)
  * Post-hoc validation `calibration` (`temperature`, `prior_bias`, ECE before/after)
  * `mahalanobis_ood` (`class_means`, `precision`, `threshold_95`, `threshold_99`)
  * `conformal_quantiles` (95% Mondrian Split Conformal coverage guarantees per class)
"""
from __future__ import annotations

import argparse
import glob
import json
import os
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch
from torch.utils.data import DataLoader, Dataset

from .calibrate import (
    fit_mahalanobis_ood,
    fit_mondrian_conformal,
    fit_temperature_and_bias,
)
from .classes_v2 import CLASS_NAMES_V2, N_CLASSES_V2
from .model_v2 import BinMLv6, ModelConfigV6


class ShardDatasetV2(Dataset):
    """In-memory multi-shard loader for small-dataset BinML v2 smoke runs.

    For full 1.44M-event training with 4-way zero-leakage splits and bounded RAM (<2.5 GB),
    use ``scripts/train_v2_local_ssd.py``.
    """

    def __init__(self, shard_paths: Sequence[str]):
        if not shard_paths:
            raise ValueError("No shard files provided")
        f146s, f087s, f213s, press, labels = [], [], [], [], []
        for p in sorted(shard_paths):
            with np.load(p) as d:
                f146s.append(d["F146"])
                f087s.append(d["F087"])
                f213s.append(d["F213"])
                press.append(d["present"])
                labels.append(d["label"])
        self.f146 = np.concatenate(f146s, axis=0)
        self.f087 = np.concatenate(f087s, axis=0)
        self.f213 = np.concatenate(f213s, axis=0)
        self.present = np.concatenate(press, axis=0)
        self.labels = np.concatenate(labels, axis=0).astype(np.int64)

    def __len__(self) -> int:
        return int(self.labels.size)

    def __getitem__(self, idx: int):
        return (
            torch.from_numpy(self.f146[idx].astype(np.float32)),
            torch.from_numpy(self.f087[idx].astype(np.float32)),
            torch.from_numpy(self.f213[idx].astype(np.float32)),
            torch.from_numpy(self.present[idx].astype(np.bool_)),
            int(self.labels[idx]),
        )


def _auto_device(requested: str = "auto") -> torch.device:
    if requested != "auto":
        return torch.device(requested)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def _collect_val_outputs(
    model: BinMLv6, loader: DataLoader, device: torch.device
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    logits_all, pooled_all, labels_all = [], [], []
    with torch.inference_mode():
        for x146, x087, x213, pres, y in loader:
            feats = {"F146": x146.to(device), "F087": x087.to(device), "F213": x213.to(device)}
            pmap = {"F146": pres[:, 0].to(device), "F087": pres[:, 1].to(device), "F213": pres[:, 2].to(device)}
            lg, pl = model(feats, pmap, return_pooled=True)
            logits_all.append(lg.cpu().numpy())
            pooled_all.append(pl.cpu().numpy())
            labels_all.append(y.numpy())
    return (
        np.concatenate(logits_all, axis=0),
        np.concatenate(pooled_all, axis=0),
        np.concatenate(labels_all, axis=0),
    )


def train_binml_v2(
    shard_paths: Sequence[str],
    out_path: str,
    epochs: int = 20,
    batch_size: int = 128,
    lr: float = 1.5e-3,
    val_frac: float = 0.15,
    device_str: str = "auto",
    cfg: Optional[ModelConfigV6] = None,
    seed: int = 42,
) -> Dict[str, Any]:
    """Train BinMLv6 on `.npz` shards, fit post-hoc calibration/OOD/conformal, and save checkpoint."""
    torch.manual_seed(seed)
    np.random.seed(seed)
    device = _auto_device(device_str)

    ds = ShardDatasetV2(shard_paths)
    n_total = len(ds)
    n_val = max(1, int(round(n_total * val_frac)))
    n_train = max(1, n_total - n_val)
    perm = np.random.default_rng(seed).permutation(n_total)
    train_ds = torch.utils.data.Subset(ds, perm[:n_train].tolist())
    val_ds = torch.utils.data.Subset(ds, perm[n_train:].tolist())

    train_loader = DataLoader(train_ds, batch_size=batch_size, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=batch_size, shuffle=False)

    cfg = cfg or ModelConfigV6()
    model = BinMLv6(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))

    # Inverse-sqrt class weights to keep rare/subtle classes (Transit, FFP, StellarFlare) balanced
    tr_labels = ds.labels[perm[:n_train]]
    counts = np.bincount(tr_labels, minlength=N_CLASSES_V2).astype(np.float64)
    cw = np.where(counts > 0, (counts.sum() / np.maximum(counts, 1.0)) ** 0.5, 1.0)
    cw = cw / cw.mean()
    class_weights = torch.tensor(cw, dtype=torch.float32, device=device)

    best_val_loss = float("inf")
    best_state = None
    history: List[Dict[str, float]] = []
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        tr_loss_sum, tr_n = 0.0, 0
        for x146, x087, x213, pres, y in train_loader:
            feats = {"F146": x146.to(device), "F087": x087.to(device), "F213": x213.to(device)}
            drop87 = torch.rand(pres.shape[0], device=device) < 0.20
            drop213 = torch.rand(pres.shape[0], device=device) < 0.20
            pmap = {
                "F146": pres[:, 0].to(device),
                "F087": pres[:, 1].to(device) & ~drop87,
                "F213": pres[:, 2].to(device) & ~drop213,
            }
            yt = y.to(device)
            opt.zero_grad(set_to_none=True)
            lg = model(feats, pmap)
            loss = model.logit_norm_loss(lg, yt, class_weights=class_weights)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            tr_loss_sum += float(loss.item()) * yt.size(0)
            tr_n += int(yt.size(0))
        sched.step()

        val_lg, _, val_y = _collect_val_outputs(model, val_loader, device)
        val_t = torch.from_numpy(val_lg).to(device)
        val_yt = torch.from_numpy(val_y).to(device)
        val_loss = float(model.logit_norm_loss(val_t, val_yt).item())
        val_acc = float((val_lg.argmax(axis=1) == val_y).mean())
        history.append({"epoch": ep, "train_loss": round(tr_loss_sum / max(tr_n, 1), 4),
                        "val_loss": round(val_loss, 4), "val_acc": round(val_acc, 4)})
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)

    # Fit post-hoc calibration (T + bias), Mahalanobis OOD, and 95% Mondrian Conformal quantiles
    val_lg, val_pl, val_y = _collect_val_outputs(model, val_loader, device)
    cal = fit_temperature_and_bias(
        val_lg, val_y,
        normalize_logits=cfg.use_logit_norm,
        init_temperature=cfg.logit_norm_tau if cfg.use_logit_norm else 1.0,
    )
    cal_probs = cal.apply(val_lg)
    maha = fit_mahalanobis_ood(val_pl, val_y, n_classes=N_CLASSES_V2)
    conf_q = fit_mondrian_conformal(cal_probs, val_y, n_classes=N_CLASSES_V2, alpha=0.05)

    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    payload = {
        "model": best_state or model.state_dict(),
        "config": cfg.__dict__,
        "class_names": list(CLASS_NAMES_V2),
        "calibration": cal.to_dict(),
        "mahalanobis_ood": {
            "class_means": maha.class_means.astype(np.float32),
            "precision": maha.precision.astype(np.float32),
            "threshold_95": maha.threshold_95,
            "threshold_99": maha.threshold_99,
        },
        "conformal_q95": conf_q.astype(np.float64),
        "history": history,
    }
    torch.save(payload, out_path)
    return {
        "out_path": out_path,
        "device": str(device),
        "n_params": model.n_params(),
        "n_train": n_train,
        "n_val": n_val,
        "best_val_loss": round(best_val_loss, 4),
        "val_acc": round(float((cal_probs.argmax(axis=1) == val_y).mean()), 4),
        "ece_before": round(cal.ece_before, 5),
        "ece_after": round(cal.ece_after, 5),
        "elapsed_s": round(time.perf_counter() - t0, 2),
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Train 10-class BinML v2 (BinMLv6) with calibration & OOD.")
    ap.add_argument("--shards", required=True, help="Glob pattern of .npz shards (e.g. '/data/*.npz')")
    ap.add_argument("--out", required=True, help="Output checkpoint .pt path")
    ap.add_argument("--epochs", type=int, default=25)
    ap.add_argument("--batch-size", type=int, default=256)
    ap.add_argument("--lr", type=float, default=1.5e-3)
    ap.add_argument("--device", default="auto")
    ap.add_argument("--seed", type=int, default=42)
    args = ap.parse_args()

    paths = sorted(glob.glob(args.shards))
    stats = train_binml_v2(
        shard_paths=paths, out_path=args.out,
        epochs=args.epochs, batch_size=args.batch_size,
        lr=args.lr, device_str=args.device, seed=args.seed,
    )
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
