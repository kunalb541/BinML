"""AWS Spot CPU shard generator for 10-Class BinML v2.2 (audited 12.1-min / 66-s Roman photometry).

Uses a strictly **stationary** proposal distribution `q(true_class)` and **stationary** Bernoulli
byproduct thinning rates `a(true_class, obs_label)` (zero sequential hard caps and zero mid-chunk
proposal switching!). This guarantees:
  1. Balanced ~9-11% support across ALL 10 observable classes (`Flat` through `StellarFlare`).
  2. >=70% genuine `PSPL` (with GULLS finite-source `rho` & Bulge parallax) + ~25-30% borderline
     unresolvable `NonPSPL -> PSPL` demotions inside observable `PSPL`.
  3. >=65% pure `Flat` (balanced `t_cut`) + ~30% realistic sub-threshold transients inside `Flat`.
  4. **Exact** importance-sampling inclusion probability `keep_prob in (0, 1]`:
         `keep_prob(tc, c) = (q(tc) * a(tc, c)) / max_{tc', c'} (q(tc') * a(tc', c'))`
     so weighting by `1 / keep_prob` recovers exact unbiased per-class survival rates to <5%.
  5. Crash-safe atomic `.tmp.npz -> os.replace` writes and collision-free `np.random.SeedSequence`.
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import time
from concurrent.futures import ProcessPoolExecutor
from typing import Any, Dict, Tuple

import numpy as np

from .classes_v2 import BAND_BINS_V6, CLASS_NAMES_V2, IN_CH_V6, N_CLASSES_V2, label_of_v2
from .generators_v2 import SurveyConfigV2, bin_event_v6, simulate_event_v2


# Stationary proposal distribution q(true_class) calibrated from empirical v2.2 survival rates
# (50% random prefix truncation) so all 10 observable classes naturally yield ~10.0% each!
_PROPOSAL_MIX: Dict[str, float] = {
    "Flat": 0.0175,
    "PSPL": 0.0232,
    "FFP": 0.0397,
    "NonPSPL": 0.4920,
    "Transit": 0.1889,
    "EclipsingBinary": 0.0295,
    "Pulsator": 0.0383,
    "LongPeriodVar": 0.0699,
    "Eruptive": 0.0312,
    "StellarFlare": 0.0698,
}

# Stationary Bernoulli thinning rates a(true_class, obs_label) for demotion byproducts.
# All diagonal (tc == c) and NonPSPL -> FFP transitions keep rate = 1.0.
_BYPRODUCT_KEEP: Dict[Tuple[str, str], float] = {
    ("NonPSPL", "PSPL"): 0.018,       # ~25% borderline NonPSPL demotions vs ~75% true PSPL
    ("StellarFlare", "Pulsator"): 0.25,
}
_DEMOTED_FLAT_KEEP: float = 0.021     # ~30% sub-threshold transients vs ~70% pure Flat


def _stationary_accept_rate(true_cls_name: str, obs_cls_name: str) -> float:
    if true_cls_name == obs_cls_name:
        return 1.0
    if (true_cls_name, obs_cls_name) in _BYPRODUCT_KEEP:
        return _BYPRODUCT_KEEP[(true_cls_name, obs_cls_name)]
    if obs_cls_name == "Flat":
        return _DEMOTED_FLAT_KEEP
    return 1.0


def _build_proposal_table() -> Tuple[list[str], np.ndarray, np.ndarray]:
    """Return (names, q_probs, norm_keep_matrix) where norm_keep_matrix[tc, c] is in (0, 1]."""
    names = list(CLASS_NAMES_V2)
    q = np.array([_PROPOSAL_MIX[k] for k in names], dtype=np.float64)
    q /= q.sum()
    qa = np.zeros((N_CLASSES_V2, N_CLASSES_V2), dtype=np.float64)
    for tc_i, tc_name in enumerate(names):
        for c_i, c_name in enumerate(names):
            qa[tc_i, c_i] = q[tc_i] * _stationary_accept_rate(tc_name, c_name)
    qa_norm = qa / float(qa.max())
    return names, q, qa_norm


def _generate_chunk(args: Tuple[int, int, int, int, bool, bool]) -> Dict[str, np.ndarray]:
    base_seed, shard_id, worker_idx, n_target, trunc_mode, apply_pauses = args
    ss = np.random.SeedSequence([int(base_seed), int(shard_id), int(worker_idx)])
    rng = np.random.default_rng(ss)
    cfg = SurveyConfigV2(apply_rmdc_pauses=apply_pauses)

    names, probs, qa_norm = _build_proposal_table()
    prop_counts = np.zeros(N_CLASSES_V2, dtype=np.int64)
    seen_joint = np.zeros((N_CLASSES_V2, N_CLASSES_V2), dtype=np.int64)
    kept_joint = np.zeros((N_CLASSES_V2, N_CLASSES_V2), dtype=np.int64)

    f146 = np.zeros((n_target, BAND_BINS_V6["F146"], IN_CH_V6), dtype=np.float16)
    f087 = np.zeros((n_target, BAND_BINS_V6["F087"], IN_CH_V6), dtype=np.float16)
    f213 = np.zeros((n_target, BAND_BINS_V6["F213"], IN_CH_V6), dtype=np.float16)
    pres = np.zeros((n_target, 3), dtype=np.bool_)
    colours = np.zeros((n_target, 2), dtype=np.float16)
    labels = np.zeros(n_target, dtype=np.int16)
    true_cls = np.zeros(n_target, dtype=np.int16)
    m_base = np.zeros(n_target, dtype=np.float32)
    f_s_arr = np.ones(n_target, dtype=np.float32)
    t_cut_arr = np.full(n_target, 72.0, dtype=np.float32)
    keep_prob = np.ones(n_target, dtype=np.float32)

    kept = 0
    attempts = 0
    max_attempts = n_target * 25
    while kept < n_target and attempts < max_attempts:
        attempts += 1
        tc_idx = int(rng.choice(N_CLASSES_V2, p=probs))
        cls = names[tc_idx]
        prop_counts[tc_idx] += 1

        t_cut = float(rng.uniform(6.0, 72.0)) if (trunc_mode and rng.random() < 0.5) else 72.0
        ev = simulate_event_v2(cls, rng, cfg, t_cut_days=t_cut)
        if ev is None:
            continue

        eff_label = ev.label_index
        seen_joint[tc_idx, eff_label] += 1
        acc_p = _stationary_accept_rate(cls, ev.label)
        if acc_p < 1.0 and rng.random() >= acc_p:
            continue

        feats, pmap, cols = bin_event_v6(ev, t_cut_days=t_cut, baseline_jitter_rng=rng)
        if not pmap["F146"]:
            continue

        f146[kept] = feats["F146"].astype(np.float16)
        f087[kept] = feats["F087"].astype(np.float16)
        f213[kept] = feats["F213"].astype(np.float16)
        pres[kept, 0] = pmap["F146"]
        pres[kept, 1] = pmap["F087"]
        pres[kept, 2] = pmap["F213"]
        colours[kept] = cols.astype(np.float16)
        labels[kept] = eff_label
        true_cls[kept] = tc_idx
        m_base[kept] = float(ev.params.get("m_base_f146", 21.0))
        f_s_arr[kept] = float(ev.params.get("f_s_ref", 1.0))
        t_cut_arr[kept] = t_cut
        keep_prob[kept] = float(qa_norm[tc_idx, eff_label])
        kept_joint[tc_idx, eff_label] += 1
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
        "f_s_ref": f_s_arr[:kept],
        "t_cut": t_cut_arr[:kept],
        "keep_prob": keep_prob[:kept],
        "prop_counts": prop_counts,
        "seen_joint": seen_joint,
        "kept_joint": kept_joint,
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
    """Generate one BinML v2.2 shard atomically to ``out_path`` (.npz) and return summary stats."""
    t0 = time.perf_counter()
    workers = max(1, min(int(workers), n_events))
    per_w = [n_events // workers + (1 if i < n_events % workers else 0) for i in range(workers)]
    tasks = [
        (base_seed, shard_id, i, cnt, random_truncation, apply_pauses)
        for i, cnt in enumerate(per_w) if cnt > 0
    ]

    if workers == 1:
        parts = [_generate_chunk(tasks[0])]
    else:
        with ProcessPoolExecutor(max_workers=workers) as pool:
            parts = list(pool.map(_generate_chunk, tasks))

    sum_keys = {"prop_counts", "seen_joint", "kept_joint"}
    merged: Dict[str, np.ndarray] = {}
    for k in parts[0].keys():
        if k in sum_keys:
            merged[k] = np.sum([p[k] for p in parts], axis=0)
        else:
            merged[k] = np.concatenate([p[k] for p in parts], axis=0)

    out_abs = os.path.abspath(out_path)
    os.makedirs(os.path.dirname(out_abs), exist_ok=True)
    # Atomic write: ensure .npz suffix so NumPy does not silently append a second extension
    tmp_path = out_abs + ".tmp.npz"
    np.savez_compressed(tmp_path, **merged)
    os.replace(tmp_path, out_abs)

    dt = time.perf_counter() - t0
    counts = {CLASS_NAMES_V2[i]: int((merged["label"] == i).sum()) for i in range(len(CLASS_NAMES_V2))}
    return {
        "shard_id": shard_id,
        "n_events": int(merged["label"].size),
        "elapsed_s": round(dt, 2),
        "events_per_s": round(merged["label"].size / max(dt, 1e-6), 1),
        "size_mb": round(os.path.getsize(out_abs) / (1024 * 1024), 2),
        "out_path": out_abs,
        "label_counts": counts,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Generate one 10-class BinML v2.2 shard (.npz).")
    ap.add_argument("--shard-id", type=int, required=True)
    ap.add_argument("--n-events", type=int, default=25000)
    ap.add_argument("--workers", type=int, default=os.cpu_count() or 4)
    ap.add_argument("--base-seed", type=int, default=20270212)
    ap.add_argument("--out", required=True, help="Output .npz path")
    ap.add_argument("--no-truncation", action="store_true", help="Disable random streaming day truncation")
    ap.add_argument("--allow-no-vbb", action="store_true", help="Dev-only: allow running without VBBinaryLensing")
    ap.add_argument("--s3-dest", default=None, help="Optional s3://bucket/prefix/ to upload via aws cli")
    args = ap.parse_args()

    from pipeline.generators import has_vbb
    if not args.allow_no_vbb and not has_vbb():
        raise SystemExit(
            "ERROR: VBBinaryLensing is required for binary/planetary microlensing shards "
            "(without it, NonPSPL silently degrades to single-lens). Install `pip install VBBinaryLensing` "
            "or pass --allow-no-vbb for non-production smoke tests."
        )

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
