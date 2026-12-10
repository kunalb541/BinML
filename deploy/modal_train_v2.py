"""Turnkey Modal GPU Trainer for 10-Class BinML v2 (BinMLv6) — burns ~$1-$4 of $30 free credits!

Zero long-lived AWS credentials required on Modal! Uses a short-lived local presigned URL
manifest so Modal downloads shards directly from S3 onto a persistent Modal Volume once,
then trains 1..3 seeds on an A100/A10G GPU in BF16 with LogitNorm, post-hoc Temperature+Bias
calibration, 128-D Mahalanobis OOD, and 95% Mondrian Split Conformal quantiles.

Quick Start (after `pip install modal && modal setup`):
  1. Generate a 2-hour presigned manifest of your S3 shards (zero keys leave your Mac!):
       python3 deploy/modal_train_v2.py --make-manifest /tmp/v2_manifest.json \
           --bucket "$BINML_V2_BUCKET"
  2. Sync shards onto Modal Volume + train Seed 1 on A100 (~15-25 min, ~$0.80!):
       modal run deploy/modal_train_v2.py --manifest /tmp/v2_manifest.json --seed 1 --epochs 25
  3. Train Seeds 2 & 3 (reuses cached Modal Volume — zero re-download!):
       modal run deploy/modal_train_v2.py --seed 2 --epochs 25
       modal run deploy/modal_train_v2.py --seed 3 --epochs 25
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

# Allow running `--make-manifest` locally even before `pip install modal`!
if "--make-manifest" in sys.argv:
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-manifest", required=True)
    ap.add_argument("--bucket", default=os.environ.get("BINML_V2_BUCKET", ""), required=not bool(os.environ.get("BINML_V2_BUCKET")))
    ap.add_argument("--prefix", default="shards_v21/")
    ap.add_argument("--expires", type=int, default=7200)
    args = ap.parse_args()

    out = subprocess.check_output(
        ["aws", "s3", "ls", f"s3://{args.bucket}/{args.prefix}", "--region", "us-east-1"],
        text=True,
    )
    keys = [
        f"{args.prefix}{line.split()[-1]}"
        for line in out.splitlines()
        if line.strip().endswith(".npz")
    ]
    manifest = []
    for k in sorted(keys):
        url = subprocess.check_output(
            ["aws", "s3", "presign", f"s3://{args.bucket}/{k}", "--region", "us-east-1",
             "--expires-in", str(args.expires)],
            text=True,
        ).strip()
        manifest.append({"name": os.path.basename(k), "url": url})
    Path(args.make_manifest).write_text(json.dumps(manifest, indent=2))
    print(f"Wrote {len(manifest)} presigned shard URLs to {args.make_manifest} (valid {args.expires}s)")
    raise SystemExit(0)

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]

app = modal.App("roman-binml-v2")
vol = modal.Volume.from_name("roman-binml-v2-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.3", "numpy>=1.26", "scipy>=1.12", "httpx>=0.27")
    .add_local_dir(str(REPO_ROOT / "pipeline"), remote_path="/root/repo/pipeline")
)


@app.function(image=image, volumes={"/vol": vol}, timeout=1800, cpu=8)
def sync_shards_to_volume(manifest: List[Dict[str, str]]) -> Dict[str, Any]:
    """Download missing S3 shards concurrently onto Modal's persistent SSD Volume."""
    from concurrent.futures import ThreadPoolExecutor
    import httpx

    shard_dir = Path("/vol/shards")
    shard_dir.mkdir(parents=True, exist_ok=True)
    todo = [item for item in manifest if not (shard_dir / item["name"]).is_file()]

    def _dl(item: Dict[str, str]) -> str:
        dest = shard_dir / item["name"]
        tmp = shard_dir / (item["name"] + ".part")
        with httpx.stream("GET", item["url"], timeout=180.0, follow_redirects=True) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_bytes(chunk_size=1024 * 1024):
                    f.write(chunk)
        tmp.replace(dest)
        return item["name"]

    done = []
    if todo:
        with ThreadPoolExecutor(max_workers=12) as pool:
            done = list(pool.map(_dl, todo))
    vol.commit()
    total_files = sorted(p.name for p in shard_dir.glob("*.npz"))
    return {"downloaded_now": len(done), "total_cached_shards": len(total_files)}


@app.function(
    image=image,
    gpu="A100",
    cpu=8,
    memory=32768,
    volumes={"/vol": vol},
    timeout=7200,
)
def train_v2_on_gpu(
    seed: int = 1,
    epochs: int = 25,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    val_shards: int = 6,
    shards_per_chunk: int = 12,
    d_model: int = 128,
    n_layers: int = 5,
) -> Dict[str, Any]:
    """Memory-safe BF16 A100 trainer + calibration/Mahalanobis/Conformal fitter for BinMLv6."""
    import sys as _sys
    import time
    import numpy as np
    import torch

    _sys.path.insert(0, "/root/repo")
    from pipeline.v2.calibrate import (
        fit_mahalanobis_ood,
        fit_mondrian_conformal,
        fit_temperature_and_bias,
    )
    from pipeline.v2.classes_v2 import CLASS_NAMES_V2, N_CLASSES_V2
    from pipeline.v2.model_v2 import BinMLv6, ModelConfigV6

    torch.manual_seed(seed)
    np.random.seed(seed)
    torch.backends.cuda.matmul.allow_tf32 = True
    device = torch.device("cuda")

    all_shards = sorted(Path("/vol/shards").glob("*.npz"))
    if len(all_shards) < 2:
        raise RuntimeError(f"Need >= 2 shards in /vol/shards, found {len(all_shards)}")
    n_val = max(1, min(val_shards, len(all_shards) // 5))
    tr_paths = all_shards[:-n_val]
    va_paths = all_shards[-n_val:]
    print(f"Training on {len(tr_paths)} shards, validating on {len(va_paths)} disjoint shards (GPU: {torch.cuda.get_device_name(0)})")

    def _load_group(paths: List[Path]):
        f146, f087, f213, pres, lab = [], [], [], [], []
        for p in paths:
            d = np.load(p)
            f146.append(d["F146"]); f087.append(d["F087"]); f213.append(d["F213"])
            pres.append(d["present"]); lab.append(d["label"])
        return (
            np.concatenate(f146, axis=0),
            np.concatenate(f087, axis=0),
            np.concatenate(f213, axis=0),
            np.concatenate(pres, axis=0),
            np.concatenate(lab, axis=0).astype(np.int64),
        )

    va_data = _load_group(va_paths)
    print(f"Loaded validation split: {va_data[4].size:,} events")

    # Estimate global class weights from validation + first chunk
    counts = np.bincount(va_data[4], minlength=N_CLASSES_V2).astype(np.float64)
    cw = np.where(counts > 0, (counts.sum() / np.maximum(counts, 1.0)) ** 0.5, 1.0)
    cw = cw / cw.mean()
    class_weights = torch.tensor(cw, dtype=torch.float32, device=device)

    cfg = ModelConfigV6(d_model=d_model, n_layers=n_layers, n_heads=4, dim_ff=d_model * 3)
    model = BinMLv6(cfg).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(epochs, 1))
    print(f"BinMLv6 parameters: {model.n_params():,}")

    def _eval_val():
        model.eval()
        f146, f087, f213, pres, lab = va_data
        lgs, pls = [], []
        with torch.inference_mode(), torch.amp.autocast("cuda", dtype=torch.bfloat16):
            for i in range(0, lab.size, batch_size * 2):
                j = min(lab.size, i + batch_size * 2)
                feats = {
                    "F146": torch.from_numpy(f146[i:j]).to(device, dtype=torch.float32),
                    "F087": torch.from_numpy(f087[i:j]).to(device, dtype=torch.float32),
                    "F213": torch.from_numpy(f213[i:j]).to(device, dtype=torch.float32),
                }
                pr = torch.from_numpy(pres[i:j]).to(device)
                pmap = {"F146": pr[:, 0], "F087": pr[:, 1], "F213": pr[:, 2]}
                lg, pl = model(feats, pmap, return_pooled=True)
                lgs.append(lg.float().cpu().numpy())
                pls.append(pl.float().cpu().numpy())
        return np.concatenate(lgs, axis=0), np.concatenate(pls, axis=0), lab

    rng = np.random.default_rng(seed)
    best_val_loss = float("inf")
    best_state = None
    history = []
    t0 = time.perf_counter()

    for ep in range(1, epochs + 1):
        model.train()
        ep_t0 = time.perf_counter()
        perm_shards = [tr_paths[i] for i in rng.permutation(len(tr_paths))]
        tr_loss_sum, tr_n = 0.0, 0
        for s0 in range(0, len(perm_shards), shards_per_chunk):
            f146, f087, f213, pres, lab = _load_group(perm_shards[s0:s0 + shards_per_chunk])
            order = rng.permutation(lab.size)
            for i in range(0, lab.size, batch_size):
                idx = order[i:i + batch_size]
                feats = {
                    "F146": torch.from_numpy(f146[idx]).to(device, dtype=torch.float32),
                    "F087": torch.from_numpy(f087[idx]).to(device, dtype=torch.float32),
                    "F213": torch.from_numpy(f213[idx]).to(device, dtype=torch.float32),
                }
                pr = torch.from_numpy(pres[idx]).to(device)
                # 20% random colour-band dropout during training prevents F087/F213 presence shortcuts
                drop87 = torch.rand(pr.shape[0], device=device) < 0.20
                drop213 = torch.rand(pr.shape[0], device=device) < 0.20
                pmap = {"F146": pr[:, 0], "F087": pr[:, 1] & ~drop87, "F213": pr[:, 2] & ~drop213}
                yt = torch.from_numpy(lab[idx]).to(device)
                opt.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg = model(feats, pmap)
                    loss = model.logit_norm_loss(lg, yt, class_weights=class_weights)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                opt.step()
                tr_loss_sum += float(loss.item()) * yt.size(0)
                tr_n += int(yt.size(0))
        sched.step()

        val_lg, _, val_y = _eval_val()
        val_loss = float(torch.nn.functional.cross_entropy(torch.from_numpy(val_lg), torch.from_numpy(val_y)).item())
        val_acc = float((val_lg.argmax(axis=1) == val_y).mean())
        row = {
            "epoch": ep,
            "train_loss": round(tr_loss_sum / max(tr_n, 1), 4),
            "val_loss": round(val_loss, 4),
            "val_acc": round(val_acc, 4),
            "sec": round(time.perf_counter() - ep_t0, 1),
        }
        history.append(row)
        print(f"Epoch {ep:02d}/{epochs} | tr_loss={row['train_loss']:.4f} | val_loss={row['val_loss']:.4f} | val_acc={row['val_acc']:.4f} | {row['sec']}s")
        if val_loss < best_val_loss:
            best_val_loss = val_loss
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

    if best_state is not None:
        model.load_state_dict(best_state)
    val_lg, val_pl, val_y = _eval_val()
    cal = fit_temperature_and_bias(val_lg, val_y)
    cal_probs = cal.apply(val_lg)
    maha = fit_mahalanobis_ood(val_pl, val_y, n_classes=N_CLASSES_V2)
    conf_q = fit_mondrian_conformal(cal_probs, val_y, n_classes=N_CLASSES_V2, alpha=0.05)

    # Per-class precision / recall / F1 on strictly held-out validation shards
    preds = cal_probs.argmax(axis=1)
    per_class = {}
    for c, cname in enumerate(CLASS_NAMES_V2):
        tp = int(((preds == c) & (val_y == c)).sum())
        fp = int(((preds == c) & (val_y != c)).sum())
        fn = int(((preds != c) & (val_y == c)).sum())
        prec = tp / max(tp + fp, 1)
        rec = tp / max(tp + fn, 1)
        f1 = 2 * prec * rec / max(prec + rec, 1e-12)
        per_class[cname] = {"support": tp + fn, "precision": round(prec, 4), "recall": round(rec, 4), "f1": round(f1, 4)}

    ckpt_dir = Path("/vol/checkpoints")
    ckpt_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = ckpt_dir / f"binml_v2_s{seed}.pt"
    metrics_path = ckpt_dir / f"binml_v2_s{seed}_metrics.json"

    torch.save({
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
        "conformal_q95": conf_q.astype(np.float32),
        "per_class_val": per_class,
        "history": history,
    }, ckpt_path)

    summary = {
        "seed": seed,
        "n_train_shards": len(tr_paths),
        "n_val_events": int(val_y.size),
        "val_acc": round(float((preds == val_y).mean()), 4),
        "ece_before": round(cal.ece_before, 5),
        "ece_after": round(cal.ece_after, 5),
        "maha_q95": round(maha.threshold_95, 2),
        "maha_q99": round(maha.threshold_99, 2),
        "elapsed_s": round(time.perf_counter() - t0, 1),
        "per_class_val": per_class,
        "ckpt_volume_path": str(ckpt_path),
    }
    metrics_path.write_text(json.dumps(summary, indent=2))
    vol.commit()
    return {
        "summary": summary,
        "ckpt_bytes": ckpt_path.read_bytes(),
    }


@app.local_entrypoint()
def main(
    manifest: str = "",
    seed: int = 1,
    epochs: int = 25,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    out_dir: str = "checkpoints_v2",
):
    if manifest:
        items = json.loads(Path(manifest).read_text())
        print(f"Syncing {len(items)} shards to Modal Volume...")
        sync_res = sync_shards_to_volume.remote(items)
        print("Sync complete:", sync_res)

    print(f"Launching BinML v2 Seed {seed} on Modal A100 ({epochs} epochs)...")
    res = train_v2_on_gpu.remote(seed=seed, epochs=epochs, batch_size=batch_size, lr=lr)
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    ckpt_local = out / f"binml_v2_s{seed}.pt"
    metrics_local = out / f"binml_v2_s{seed}_metrics.json"
    ckpt_local.write_bytes(res["ckpt_bytes"])
    metrics_local.write_text(json.dumps(res["summary"], indent=2))
    print(json.dumps(res["summary"], indent=2))
    print(f"\nSaved trained checkpoint -> {ckpt_local}")
