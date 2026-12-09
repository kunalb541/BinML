"""AWS Spot CPU shard generator for 10-Class BinML v2 (audited 12.1-min / 66-s Roman photometry).

Designed to run across a fleet of 64-96 vCPU AWS Spot instances in `us-east-1` using your
existing Spot pattern (one shard per worker / seed, uploading directly to S3 on completion):

    python -m pipeline.v2.run_shard_v2 \
        --shard-id 0 --n-events 50000 --workers 16 \
        --out /tmp/binml_v2_shard_0000.npz \
        --s3-dest s3://YOUR-BUCKET/binml-v2-shards/

Each shard stores float16 9-channel binned tensors `(F146: 1024x9, F087: 96x9, F213: 96x9)`
plus band presence flags, colours, true_class, observable label, and key physical metadata
(~20 KB/event uncompressed -> ~4 KB/event compressed, so 5M events = ~20 GB on S3!).
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, List, Tuple

import numpy as np

from .classes_v2 import CLASS_NAMES_V2, DEFAULT_SHARD_MIX_V2, label_of_v2
from .generators_v2 import SurveyConfigV2, bin_event_v6, simulate_event_v2
from .model_v2 import BAND_BINS_V6, IN_CH_V6


def _generate_chunk(args: Tuple[int, int, int, bool]) -> Dict[str, np.ndarray]:
    seed, n_target, trunc_mode, apply_pauses = args
    rng = np.random.default_rng(seed)
    cfg = SurveyConfigV2(apply_rmdc_pauses=apply_pauses)

    names = list(DEFAULT_SHARD_MIX_V2.keys())
    probs = np.array([DEFAULT_SHARD_MIX_V2[k] for k in names], dtype=np.float64)
    probs /= probs.sum()

    f146 = np.zeros((n_target, BAND_BINS_V6["F146"], IN_CH_V6), dtype=np.float16)
    f087 = np.zeros((n_target, BAND_BINS_V6["F087"], IN_CH_V6), dtype=np.float16)
    f213 = np.zeros((n_target, BAND_BINS_V6["F213"], IN_CH_V6), dtype=np.float16)
    pres = np.zeros((n_target, 3), dtype=np.bool_)
    colours = np.zeros((n_target, 2), dtype=np.float16)
    labels = np.zeros(n_target, dtype=np.int16)
    true_cls = np.zeros(n_target, dtype=np.int16)
    m_base = np.zeros(n_target, dtype=np.float32)
    t_cut_arr = np.full(n_target, 72.0, dtype=np.float32)

    kept = 0
    attempts = 0
    max_attempts = n_target * 4
    while kept < n_target and attempts < max_attempts:
        attempts += 1
        cls = str(rng.choice(names, p=probs))
        ev = simulate_event_v2(cls, rng, cfg)
        if ev is None:
            continue
        # Optionally draw streaming truncation day (50% full 72d, 50% partial [4, 72]d)
        if trunc_mode and rng.random() < 0.5:
            t_cut = float(rng.uniform(4.0, 72.0))
        else:
            t_cut = 72.0
        feats, pmap, cols = bin_event_v6(ev, t_cut_days=t_cut)
        if not pmap["F146"]:
            continue

        f146[kept] = feats["F146"].astype(np.float16)
        f087[kept] = feats["F087"].astype(np.float16)
        f213[kept] = feats["F213"].astype(np.float16)
        pres[kept, 0] = pmap["F146"]
        pres[kept, 1] = pmap["F087"]
        pres[kept, 2] = pmap["F213"]
        colours[kept] = cols.astype(np.float16)
        labels[kept] = ev.label_index
        true_cls[kept] = label_of_v2(ev.true_class)
        m_base[kept] = float(ev.params.get("m_base_f146", 21.0))
        t_cut_arr[kept] = t_cut
        kept += 1

    return {
        "F146": f146[:kept],
        "F087": f087[:kept],
        "F213": f213[:kept],
        "present": pres[:kept],
        "colours": colours[:kept],
        "label": labels[:kept],
        "true_class": true_cls[:kept],
        "m_base": m_base[:kept],
        "t_cut": t_cut_arr[:kept],
    }


def generate_shard_v2(
    shard_id: int,
    n_events: int,
    out_path: str,
    workers: int = 1,
    base_seed: int = 20270212,
    random_truncation: bool = True,
    apply_pauses: bool = True,
) -> Dict[str, Any]:
    """Generate one BinML v2 shard to ``out_path`` (.npz) and return summary statistics."""
    t0 = time.perf_counter()
    workers = max(1, min(int(workers), n_events))
    per_w = [n_events // workers + (1 if i < n_events % workers else 0) for i in range(workers)]
    tasks = [
        (base_seed + shard_id * 1009 + i * 37, cnt, random_truncation, apply_pauses)
        for i, cnt in enumerate(per_w) if cnt > 0
    ]

    if workers == 1:
        parts = [_generate_chunk(tasks[0])]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            parts = list(pool.map(_generate_chunk, tasks))

    merged: Dict[str, np.ndarray] = {
        k: np.concatenate([p[k] for p in parts], axis=0) for k in parts[0].keys()
    }
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)
    np.savez_compressed(out_path, **merged)
    dt = time.perf_counter() - t0
    counts = {CLASS_NAMES_V2[i]: int((merged["label"] == i).sum()) for i in range(len(CLASS_NAMES_V2))}
    return {
        "shard_id": shard_id,
        "n_events": int(merged["label"].size),
        "elapsed_s": round(dt, 2),
        "events_per_s": round(merged["label"].size / max(dt, 1e-6), 1),
        "size_mb": round(os.path.getsize(out_path) / (1024 * 1024), 2),
        "out_path": out_path,
        "label_counts": counts,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate one 10-class BinML v2 shard (.npz).")
    ap.add_argument("--shard-id", type=int, required=True)
    ap.add_argument("--n-events", type=int, default=25000)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--base-seed", type=int, default=20270212)
    ap.add_argument("--out", required=True, help="Output .npz path")
    ap.add_argument("--no-truncation", action="store_true", help="Disable random streaming day truncation")
    ap.add_argument("--s3-dest", default=None, help="Optional s3://bucket/prefix/ to upload via aws cli")
    args = ap.parse_args()

    stats = generate_shard_v2(
        shard_id=args.shard_id,
        n_events=args.n_events,
        out_path=args.out,
        workers=args.workers,
        base_seed=args.base_seed,
        random_truncation=not args.no_truncation,
    )
    print(json.dumps(stats, indent=2))
    if args.s3_dest:
        dest = args.s3_dest.rstrip("/") + "/" + os.path.basename(args.out)
        subprocess.run(["aws", "s3", "cp", args.out, dest], check=True)
        print(f"Uploaded shard to {dest}")


if __name__ == "__main__":
    main()
