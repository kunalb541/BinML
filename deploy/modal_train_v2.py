"""Turnkey Modal A100 GPU Trainer for 10-Class BinML v2.2 (BinMLv6) — Single-Source-of-Truth.

Delegates 100% of training, 4-way zero-leakage splitting, deterministic resume, LogitNorm
Temperature+Bias calibration, BLAS 128-D Mahalanobis OOD, float64 95% Mondrian Conformal,
Level-0/1 hierarchical metrics, and diagnostic PNG plotting directly to our audited
`scripts/train_v2_local_ssd.py:run_training(...)` — zero trainer drift between local MPS
and Modal A100!

Zero long-lived AWS credentials touch Modal:
  1. Generate a 2-hour presigned URL manifest locally (reads S3 list, writes URLs only):
       python3 deploy/modal_train_v2.py --make-manifest /tmp/v22_manifest.json \
           --bucket "$BINML_V2_BUCKET" --prefix shards_v22/
  2. Sync all 144 shards onto Modal's persistent SSD Volume once (~2 min CPU, ~$0.02):
       modal run deploy/modal_train_v2.py --manifest /tmp/v22_manifest.json --sync-only
  3. Train Seed 1 on A100 (~20-30 min, ~$0.90 of $30 free credit!):
       modal run deploy/modal_train_v2.py --seed 1 --epochs 20 --batch-size 256 \
           --out-dir /Volumes/placeholder/roman-binml-v2/checkpoints/v22_s1
  4. Train Seeds 2 & 3 for a calibrated 3-seed deep ensemble (~$2.70 total!):
       modal run deploy/modal_train_v2.py --seed 2 --epochs 20 --batch-size 256 \
           --out-dir /Volumes/placeholder/roman-binml-v2/checkpoints/v22_s2
       modal run deploy/modal_train_v2.py --seed 3 --epochs 20 --batch-size 256 \
           --out-dir /Volumes/placeholder/roman-binml-v2/checkpoints/v22_s3
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
from pathlib import Path
from typing import Any, Dict, List

if "--make-manifest" in sys.argv:
    ap = argparse.ArgumentParser()
    ap.add_argument("--make-manifest", required=True)
    ap.add_argument(
        "--bucket",
        default=os.environ.get("BINML_V2_BUCKET", ""),
        required=not bool(os.environ.get("BINML_V2_BUCKET")),
    )
    ap.add_argument("--prefix", default="shards_v22/")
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
            [
                "aws", "s3", "presign", f"s3://{args.bucket}/{k}",
                "--region", "us-east-1", "--expires-in", str(args.expires),
            ],
            text=True,
        ).strip()
        manifest.append({"name": os.path.basename(k), "url": url})
    Path(args.make_manifest).write_text(json.dumps(manifest, indent=2))
    print(f"Wrote {len(manifest)} presigned shard URLs to {args.make_manifest} (valid {args.expires}s)")
    raise SystemExit(0)

import modal

REPO_ROOT = Path(__file__).resolve().parents[1]

app = modal.App("roman-binml-v22")
vol = modal.Volume.from_name("roman-binml-v2-vol", create_if_missing=True)

image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install("torch>=2.3", "numpy>=1.26", "scipy>=1.12", "matplotlib>=3.8", "httpx>=0.27")
    .add_local_dir(str(REPO_ROOT / "pipeline"), remote_path="/root/repo/pipeline")
    .add_local_file(
        str(REPO_ROOT / "scripts" / "train_v2_local_ssd.py"),
        remote_path="/root/repo/scripts/train_v2_local_ssd.py",
    )
)


@app.function(image=image, volumes={"/vol": vol}, timeout=1800, cpu=8)
def sync_shards_to_volume(manifest: List[Dict[str, str]], subdir: str = "shards_v22") -> Dict[str, Any]:
    """Download missing S3 shards concurrently onto Modal's persistent SSD Volume & verify integrity."""
    from concurrent.futures import ThreadPoolExecutor
    import httpx
    import numpy as np

    shard_dir = Path("/vol") / subdir
    shard_dir.mkdir(parents=True, exist_ok=True)
    todo = [item for item in manifest if not (shard_dir / item["name"]).is_file()]

    def _dl(item: Dict[str, str]) -> str:
        dest = shard_dir / item["name"]
        tmp = shard_dir / (item["name"] + ".part")
        with httpx.stream("GET", item["url"], timeout=240.0, follow_redirects=True) as r:
            r.raise_for_status()
            with open(tmp, "wb") as f:
                for chunk in r.iter_bytes(chunk_size=1024 * 1024):
                    f.write(chunk)
        # Verify readability immediately before atomic promote
        with np.load(tmp) as d:
            assert d["label"].size > 0 and d["F146"].shape[1:] == (1024, 9)
        tmp.replace(dest)
        return item["name"]

    done = []
    if todo:
        with ThreadPoolExecutor(max_workers=12) as pool:
            done = list(pool.map(_dl, todo))
    vol.commit()

    # Final volume verification scan across all cached shards
    all_files = sorted(shard_dir.glob("*.npz"))
    bad = []
    total_events = 0
    for p in all_files:
        try:
            with np.load(p) as d:
                total_events += int(d["label"].size)
        except Exception as exc:
            bad.append((p.name, str(exc)))
            p.unlink(missing_ok=True)
    if bad:
        vol.commit()
        raise RuntimeError(f"Corrupt shards removed on Modal Volume (rerun sync): {bad}")

    return {
        "downloaded_now": len(done),
        "total_cached_shards": len(all_files),
        "total_events": total_events,
        "subdir": subdir,
    }


@app.function(
    image=image,
    gpu="A100",
    cpu=8,
    memory=32768,
    volumes={"/vol": vol},
    timeout=10800,
)
def train_v2_on_gpu(
    seed: int = 1,
    epochs: int = 20,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    val_shards: int = 6,
    cal_shards: int = 6,
    test_shards: int = 8,
    shards_per_chunk: int = 8,
    d_model: int = 128,
    n_layers: int = 5,
    n_heads: int = 4,
    stem_channels: int = 80,
    f146_stride: int = 4,
    band_dropout: float = 0.20,
    subdir: str = "shards_v22",
    version_tag: str = "v22",
    resume: bool = True,
) -> Dict[str, Any]:
    """Run audited single-source-of-truth `train_v2_local_ssd.run_training` on Modal A100."""
    import sys as _sys

    _sys.path.insert(0, "/root/repo")
    from scripts.train_v2_local_ssd import build_parser, run_training

    shard_dir = Path("/vol") / subdir
    n_shards = len(list(shard_dir.glob("*.npz")))
    if n_shards < 4:
        raise RuntimeError(f"Expected >= 4 shards in {shard_dir}, found {n_shards}. Run --manifest first.")

    out_dir = Path("/vol/checkpoints") / f"{version_tag}_s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    argv = [
        "--shard-dir", str(shard_dir),
        "--out-dir", str(out_dir),
        "--version-tag", version_tag,
        "--val-shards", str(val_shards),
        "--cal-shards", str(cal_shards),
        "--test-shards", str(test_shards),
        "--shards-per-chunk", str(shards_per_chunk),
        "--epochs", str(epochs),
        "--batch-size", str(batch_size),
        "--lr", str(lr),
        "--band-dropout", str(band_dropout),
        "--device", "cuda",
        "--precision", "bf16",
        "--seed", str(seed),
        "--d-model", str(d_model),
        "--n-layers", str(n_layers),
        "--n-heads", str(n_heads),
        "--stem-channels", str(stem_channels),
        "--f146-stride", str(f146_stride),
        "--log-every-chunks", "4",
        "--save-every-chunks", "8",
    ]
    if resume:
        argv.append("--resume")

    args = build_parser().parse_args(argv)

    def _commit_epoch(ep: int) -> None:
        vol.commit()
        print(f"  [Modal Volume] Committed epoch {ep} checkpoint to {out_dir}", flush=True)

    summary = run_training(args, on_epoch_end=_commit_epoch)
    vol.commit()

    # Package final checkpoint, summary, progress log, and diagnostic PNGs for local download
    artifacts: Dict[str, bytes] = {}
    for fname in (
        f"binml_{version_tag}_s{seed}.pt",
        f"binml_{version_tag}_s{seed}_summary.json",
        "progress.jsonl",
        "confusion_matrix_test.png",
        "training_curves.png",
        "calibration_reliability_test.png",
    ):
        fp = out_dir / fname
        if fp.is_file():
            artifacts[fname] = fp.read_bytes()

    return {"summary": summary, "artifacts": artifacts}


@app.local_entrypoint()
def main(
    manifest: str = "",
    sync_only: bool = False,
    seed: int = 1,
    epochs: int = 20,
    batch_size: int = 256,
    lr: float = 1.5e-3,
    d_model: int = 128,
    n_layers: int = 5,
    out_dir: str = "",
    subdir: str = "shards_v22",
    version_tag: str = "v22",
    resume: bool = True,
):
    if manifest:
        items = json.loads(Path(manifest).read_text())
        sync_res = sync_shards_to_volume.remote(items, subdir=subdir)
        print("Modal volume sync:", json.dumps(sync_res, indent=2))
        if sync_only:
            return

    res = train_v2_on_gpu.remote(
        seed=seed,
        epochs=epochs,
        batch_size=batch_size,
        lr=lr,
        d_model=d_model,
        n_layers=n_layers,
        subdir=subdir,
        version_tag=version_tag,
        resume=resume,
    )
    dest = Path(out_dir) if out_dir else Path(f"checkpoints/{version_tag}_s{seed}")
    dest.mkdir(parents=True, exist_ok=True)
    for fname, blob in res["artifacts"].items():
        (dest / fname).write_bytes(blob)
    print(f"\nDownloaded {len(res['artifacts'])} artifacts -> {dest}")
    print(json.dumps(res["summary"]["test_metrics"], indent=2))
