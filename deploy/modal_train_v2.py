"""Turnkey Modal GPU Trainer for 10-Class BinML v2.2 (BinMLv6) — Single-GPU & 4x H100 DDP!

Supports TWO audited, single-source-of-truth execution paths:
  * **Default (`--gpus 4`, `H100:4` DDP + `torch.compile` + In-RAM Shard Partitioning):**
    Calls `torchrun --nproc_per_node=4 scripts/train_v2_ddp.py` on 4x NVIDIA H100 80GB SXM5
    (16 vCPUs, 96 GB RAM). Loads 1.24M train events ONCE across 4 ranks (~6.8 GB/rank, ~10 s),
    trains 24 epochs at ~65k-90k ev/s (~6-8 min total wall-clock, ~$1.80-$2.40!), runs full
    Stage 1-3 zero-leakage calibration/OOD/conformal/hierarchical evaluation on Rank 0, and
    downloads `binml_v22_s{seed}.pt`, summary JSON, progress log, and all 3 PNG plots locally.
  * **Single-GPU (`--gpus 1`, `A100` streaming):**
    Calls `scripts/train_v2_local_ssd.py:run_training` directly with per-epoch `vol.commit()`.

Quick Start:
  1. Generate presigned manifest (once per dataset):
       python3 deploy/modal_train_v2.py --make-manifest /tmp/v22_manifest.json \
           --bucket "$BINML_V2_BUCKET" --prefix shards_v22/
  2. Train Seed 1 on 4x H100 (~6-8 min!):
       modal run deploy/modal_train_v2.py --seed 1 --epochs 24 --batch-size 256 --lr 3e-3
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
    ap.add_argument("--min-shard", type=int, default=0, help="Inclusive minimum shard ID")
    ap.add_argument("--max-shard", type=int, default=999999, help="Inclusive maximum shard ID")
    ap.add_argument("--expires", type=int, default=7200)
    args = ap.parse_args()

    import re as _re
    prefix = (args.prefix.rstrip("/") + "/") if args.prefix else ""
    out = subprocess.check_output(
        ["aws", "s3", "ls", f"s3://{args.bucket}/{prefix}", "--region", "us-east-1"],
        text=True,
    )
    keys = []
    for line in out.splitlines():
        toks = line.split()
        if not toks:
            continue
        fname = toks[-1]
        if not fname.endswith(".npz") or fname.endswith(".tmp.npz"):
            continue
        m = _re.search(r"(\d+)\.npz$", fname)
        if not m:
            continue
        sid = int(m.group(1))
        if sid < args.min_shard or sid > args.max_shard:
            continue
        keys.append(f"{prefix}{fname}")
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
    .add_local_file(
        str(REPO_ROOT / "scripts" / "train_v2_ddp.py"),
        remote_path="/root/repo/scripts/train_v2_ddp.py",
    )
    .add_local_file(
        str(REPO_ROOT / "scripts" / "stress_test_v2.py"),
        remote_path="/root/repo/scripts/stress_test_v2.py",
    )
)


def _collect_artifacts(out_dir: Path, version_tag: str, seed: int) -> Dict[str, bytes]:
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
    return artifacts


@app.function(image=image, volumes={"/vol": vol}, timeout=2400, cpu=12)
def sync_shards_to_volume(manifest: List[Dict[str, str]], subdir: str = "shards_v22") -> Dict[str, Any]:
    """Download missing S3 shards concurrently onto Modal's persistent SSD Volume & verify integrity."""
    from concurrent.futures import ThreadPoolExecutor
    import httpx
    import numpy as np

    vol.reload()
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
        with np.load(tmp) as d:
            assert d["label"].size > 0 and d["F146"].shape[1:] == (1024, 9)
        tmp.replace(dest)
        return item["name"]

    done = []
    if todo:
        with ThreadPoolExecutor(max_workers=16) as pool:
            done = list(pool.map(_dl, todo))
    vol.commit()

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
    gpu="H100:4",
    cpu=16,
    memory=98304,
    volumes={"/vol": vol},
    timeout=7200,
)
def train_v2_ddp_4xh100(
    seed: int = 1,
    epochs: int = 24,
    batch_size: int = 256,
    lr: float = 3.0e-3,
    val_shards: int = 6,
    cal_shards: int = 6,
    test_shards: int = 8,
    d_model: int = 128,
    n_layers: int = 5,
    n_heads: int = 4,
    stem_channels: int = 80,
    f146_stride: int = 4,
    band_dropout: float = 0.20,
    subdir: str = "shards_v22",
    version_tag: str = "v22",
    no_compile: bool = False,
    git_commit: str = "",
) -> Dict[str, Any]:
    """Run 4x H100 DDP + torch.compile + in-RAM shard-partitioned trainer (~6-8 min for 1.44M!)."""
    vol.reload()
    shard_dir = Path("/vol") / subdir
    n_shards = len(list(shard_dir.glob("*.npz")))
    if n_shards < 8:
        raise RuntimeError(f"Expected >= 8 shards in {shard_dir} for 4x GPU DDP, found {n_shards}")

    out_dir = Path("/vol/checkpoints") / f"{version_tag}_ddp_s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)

    cmd = [
        sys.executable, "-m", "torch.distributed.run",
        "--standalone", "--nproc_per_node=4",
        "/root/repo/scripts/train_v2_ddp.py",
        "--shard-dir", str(shard_dir),
        "--out-dir", str(out_dir),
        "--version-tag", version_tag,
        "--val-shards", str(val_shards),
        "--cal-shards", str(cal_shards),
        "--test-shards", str(test_shards),
        "--epochs", str(epochs),
        "--batch-size", str(batch_size),
        "--lr", str(lr),
        "--band-dropout", str(band_dropout),
        "--device", "cuda",
        "--precision", "bf16",
        "--load-workers", "4",
        "--seed", str(seed),
        "--d-model", str(d_model),
        "--n-layers", str(n_layers),
        "--n-heads", str(n_heads),
        "--stem-channels", str(stem_channels),
        "--f146-stride", str(f146_stride),
    ]
    if no_compile:
        cmd.append("--no-compile")
    if git_commit:
        cmd.extend(["--git-commit", git_commit])

    env = dict(os.environ)
    env["PYTHONPATH"] = "/root/repo"
    env["OMP_NUM_THREADS"] = "4"
    subprocess.run(cmd, check=True, env=env)
    vol.commit()

    summary_path = out_dir / f"binml_{version_tag}_s{seed}_summary.json"
    summary = json.loads(summary_path.read_text())
    return {"summary": summary, "artifacts": _collect_artifacts(out_dir, version_tag, seed)}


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
    git_commit: str = "",
) -> Dict[str, Any]:
    """Run audited single-GPU streaming `train_v2_local_ssd.run_training` on Modal A100."""
    import sys as _sys

    vol.reload()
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
    if git_commit:
        argv.extend(["--git-commit", git_commit])

    args = build_parser().parse_args(argv)
    summary = run_training(args, on_epoch_end=lambda _ep: vol.commit())
    vol.commit()
    return {"summary": summary, "artifacts": _collect_artifacts(out_dir, version_tag, seed)}


@app.function(
    image=image,
    gpu="A10G",
    cpu=4,
    memory=16384,
    volumes={"/vol": vol},
    timeout=1800,
)
def stress_test_s3_batch(
    ckpt_vol_path: str,
    shard_items: List[Dict[str, str]],
    batch_size: int = 512,
) -> Dict[str, Any]:
    """Stream-score a slice of unseen S3 presigned shards directly in RAM on GPU (zero disk bloat!)."""
    from concurrent.futures import ThreadPoolExecutor
    import io
    import sys as _sys
    import httpx
    import numpy as np
    import torch

    vol.reload()
    _sys.path.insert(0, "/root/repo")
    from scripts.stress_test_v2 import empty_accumulator, load_v2_checkpoint, score_shard_into_acc

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    model, cal, maha, conf_q95, meta = load_v2_checkpoint(ckpt_vol_path, device)

    # Hard zero-leakage guard: refuse to score ANY dev shard (train/val_select/val_cal/test)!
    used_shards = (
        set(meta.get("train_shards", []))
        | set(meta.get("val_select_shards", []))
        | set(meta.get("val_cal_shards", []))
        | set(meta.get("test_shards", []))
    )
    if not used_shards:
        raise RuntimeError(f"Checkpoint metadata missing shard split lists in {ckpt_vol_path}")
    overlap = [it["name"] for it in shard_items if it["name"] in used_shards]
    if overlap:
        raise RuntimeError(f"DATA LEAKAGE BLOCKED: stress-test manifest overlaps dev/test shards: {overlap[:5]}")

    acc = empty_accumulator()
    src_prior = meta.get("_src_prior")
    src_origin = str(meta.get("_src_prior_origin", ""))

    with httpx.Client(timeout=240.0, follow_redirects=True) as client:
        def _fetch(item: Dict[str, str]) -> Dict[str, np.ndarray]:
            import time as _time
            last_err: Exception | None = None
            for attempt in range(3):
                try:
                    r = client.get(item["url"])
                    r.raise_for_status()
                    buf = io.BytesIO(r.content)
                    with np.load(buf) as d:
                        return {k: d[k] for k in d.files}
                except Exception as exc:
                    last_err = exc
                    _time.sleep(2 * (attempt + 1))
            raise RuntimeError(f"Failed fetching {item['name']} after 3 attempts: {last_err}")

        with ThreadPoolExecutor(max_workers=2) as pool:
            fut = pool.submit(_fetch, shard_items[0]) if shard_items else None
            for idx in range(len(shard_items)):
                assert fut is not None
                shard = fut.result()
                if idx + 1 < len(shard_items):
                    fut = pool.submit(_fetch, shard_items[idx + 1])
                score_shard_into_acc(
                    acc, model, cal, maha, conf_q95, shard, device,
                    batch_size=batch_size,
                    src_prior=src_prior,
                    src_prior_origin=src_origin,
                )
                del shard
    return acc


@app.local_entrypoint()
def main(
    manifest: str = "",
    sync_only: bool = False,
    stress_manifest: str = "",
    stress_ckpt_vol: str = "/vol/checkpoints/v22_ddp_s1/binml_v22_s1.pt",
    stress_workers: int = 8,
    gpus: int = 4,
    seed: int = 1,
    epochs: int = 24,
    batch_size: int = 256,
    lr: float = 0.0,
    val_shards: int = 6,
    cal_shards: int = 6,
    test_shards: int = 8,
    d_model: int = 128,
    n_layers: int = 5,
    out_dir: str = "",
    subdir: str = "shards_v22",
    version_tag: str = "v22",
    no_compile: bool = False,
    resume: bool = True,
):
    if stress_manifest:
        import sys as _sys
        _sys.path.insert(0, str(REPO_ROOT))
        from scripts.stress_test_v2 import merge_accumulators, save_stress_test_plot, summarize_accumulator

        items = json.loads(Path(stress_manifest).read_text())
        if not items:
            raise ValueError(f"Stress-test manifest {stress_manifest} is empty")
        names = [it["name"] for it in items]
        if len(set(names)) != len(names):
            raise ValueError(f"Stress-test manifest {stress_manifest} contains duplicate shard names!")
        n_w = max(1, min(stress_workers, len(items)))
        slices = [items[i::n_w] for i in range(n_w)]
        print(f"Dispatching {len(items)} unseen S3 shards ({len(items)*10_000:,} events) across {n_w} parallel Modal A10G GPUs...")
        accs = list(stress_test_s3_batch.starmap([(stress_ckpt_vol, sl, 512) for sl in slices]))
        merged = merge_accumulators(accs)
        summary = summarize_accumulator(merged)
        dest = Path(out_dir) if out_dir else Path(f"checkpoints/{version_tag}_stress_test")
        dest.mkdir(parents=True, exist_ok=True)
        (dest / "stress_test_summary.json").write_text(json.dumps(summary, indent=2))
        png = save_stress_test_plot(summary, dest / "stress_test_diagnostics.png")
        print(f"\n=== STRESS TEST COMPLETE: {summary['n_events']:,} unseen events across {summary['n_shards']} shards -> {png} ===")
        print(json.dumps({
            "overall_macro_f1": summary["overall_unweighted"]["macro_f1"],
            "inv_keep_prob_macro_f1": summary["overall_inv_keep_prob_weighted"]["macro_f1"],
            "roman_bulge_sky_prior_96pct_flat_f1": summary["roman_bulge_sky_prior_96pct_flat"]["macro_f1"],
            "cascade_evaluation": summary["cascade_evaluation"],
            "probability_and_uncertainty": summary["probability_and_uncertainty"],
            "tail_rates": summary["tail_rates"],
        }, indent=2))
        return

    if manifest:
        items = json.loads(Path(manifest).read_text())
        sync_res = sync_shards_to_volume.remote(items, subdir=subdir)
        print("Modal volume sync:", json.dumps(sync_res, indent=2))
        if sync_only:
            return

    if gpus not in (1, 4):
        raise ValueError(f"Unsupported --gpus={gpus}; supported values are 1 (1x A100) or 4 (4x H100 DDP)")
    eff_lr = lr if lr > 0.0 else (3.0e-3 if gpus == 4 else 1.5e-3)
    try:
        git_sha = subprocess.check_output(
            ["git", "rev-parse", "--short", "HEAD"], cwd=str(REPO_ROOT), text=True
        ).strip()
    except Exception:
        git_sha = ""

    if gpus == 4:
        res = train_v2_ddp_4xh100.remote(
            seed=seed,
            epochs=epochs,
            batch_size=batch_size,
            lr=eff_lr,
            val_shards=val_shards,
            cal_shards=cal_shards,
            test_shards=test_shards,
            d_model=d_model,
            n_layers=n_layers,
            subdir=subdir,
            version_tag=version_tag,
            no_compile=no_compile,
            git_commit=git_sha,
        )
    else:
        res = train_v2_on_gpu.remote(
            seed=seed,
            epochs=epochs,
            batch_size=batch_size,
            lr=eff_lr,
            val_shards=val_shards,
            cal_shards=cal_shards,
            test_shards=test_shards,
            d_model=d_model,
            n_layers=n_layers,
            subdir=subdir,
            version_tag=version_tag,
            resume=resume,
            git_commit=git_sha,
        )

    dest = Path(out_dir) if out_dir else Path(f"checkpoints/{version_tag}_s{seed}")
    dest.mkdir(parents=True, exist_ok=True)
    for fname, blob in res["artifacts"].items():
        (dest / fname).write_bytes(blob)
    print(f"\nDownloaded {len(res['artifacts'])} artifacts -> {dest}")
    print(json.dumps(res["summary"]["test_metrics"], indent=2))
