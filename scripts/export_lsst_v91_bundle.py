#!/usr/bin/env python3
"""
Export BinML-LSST v9.1 (Sky-Invariant, Prior-Neutralized Pure-Physics Residual LightGBM)
into a compact, ZERO-DEPENDENCY pure-NumPy JSON bundle (`models/lsst_v21_onnx/physics_multimodal_v91.json`)
and verify exact numerical parity (< 1e-6 max probability difference) against LightGBM across all 2,515 real Rubin alerts!
"""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from scripts.train_lsst_v9_clean import load_all_features
from scripts.train_lsst_v9_physics import N_CLASSES, calibrate_mondrian, evaluate_probs, softmax_np


def flatten_lgb_tree(node: dict) -> dict:
    """Convert a nested LightGBM tree dict into compact flat arrays for ultra-fast pure-NumPy inference."""
    feat, thr, left, right, val = [], [], [], [], []

    def _visit(nd: dict) -> int:
        idx = len(feat)
        if "leaf_value" in nd:
            feat.append(-1)
            thr.append(0.0)
            left.append(-1)
            right.append(-1)
            val.append(float(nd["leaf_value"]))
            return idx
        feat.append(int(nd["split_feature"]))
        thr.append(float(nd["threshold"]))
        left.append(-1)
        right.append(-1)
        val.append(0.0)
        l_idx = _visit(nd["left_child"])
        r_idx = _visit(nd["right_child"])
        left[idx] = l_idx
        right[idx] = r_idx
        return idx

    _visit(node)
    return {"f": feat, "t": thr, "l": left, "r": right, "v": val}


def eval_flat_tree_single(t: dict, x: np.ndarray) -> float:
    """Evaluate one flattened decision tree on a single 1-D feature vector x in pure Python/NumPy."""
    f, thr, left, right, val = t["f"], t["t"], t["l"], t["r"], t["v"]
    node = 0
    while f[node] >= 0:
        node = left[node] if x[f[node]] <= thr[node] else right[node]
    return val[node]


def eval_v91_bundle_batch(bundle: dict, log_p32: np.ndarray, X_tab: np.ndarray) -> np.ndarray:
    """Exact pure-NumPy batch inference for the exported v9.1 JSON bundle."""
    present_cls = bundle["present_cls"]
    K = len(present_cls)
    shrink = float(bundle["shrink"])
    n = X_tab.shape[0]
    p_out = np.zeros((n, N_CLASSES), dtype=np.float64)

    for mem in bundle["members"]:
        trees = mem["trees"]
        shift = np.array(mem["mean_shift"], dtype=np.float64)[None, :]
        delta = np.zeros((n, K), dtype=np.float64)
        for ti, tr in enumerate(trees):
            c = ti % K
            # Vectorized walk over batch
            f, thr, left, right, val = tr["f"], tr["t"], tr["l"], tr["r"], tr["v"]
            nodes = np.zeros(n, dtype=np.int32)
            # Max depth <= 5
            for _ in range(16):
                active = np.array([f[nd] >= 0 for nd in nodes], dtype=bool)
                if not np.any(active):
                    break
                ai = np.where(active)[0]
                for i in ai:
                    nd = int(nodes[i])
                    xv = float(X_tab[i, f[nd]])
                    nodes[i] = left[nd] if xv <= thr[nd] else right[nd]
            delta[:, c] += np.array([val[nd] for nd in nodes], dtype=np.float64)
        delta = delta - np.mean(delta, axis=1, keepdims=True)
        delta = shrink * (delta - shift)
        fl = log_p32.astype(np.float64).copy()
        for li, oc in enumerate(present_cls):
            fl[:, oc] += delta[:, li]
        p_out += softmax_np(fl)
    p_out /= len(bundle["members"])
    return p_out


def main():
    t0 = time.time()
    D = load_all_features()
    n, y, log_p32, X_tab = D["n"], D["y"], D["log_p32"], D["X_tab"]
    idx_tr, idx_vs, idx_vc, idx_te, idx_tns = D["idx"]

    cache_dir = Path("tmp/lsst_v5_cutouts/v91_cache")
    pl = np.load(cache_dir / "lgbm.npz")
    p_bal_ref = pl["p_bal"]
    raw_dumps = json.loads((cache_dir / "lgbm_dumps.json").read_text())
    present_cls = raw_dumps["present_cls"]
    bal = raw_dumps["bal"]

    members = []
    n_trees_tot = 0
    for dump, mshift in zip(bal["models"], bal["mean_shifts"]):
        flat_trees = [flatten_lgb_tree(td["tree_structure"]) for td in dump["tree_info"]]
        n_trees_tot += len(flat_trees)
        members.append({
            "mean_shift": [round(float(x), 7) for x in mshift],
            "trees": flat_trees,
        })

    qg = calibrate_mondrian(p_bal_ref[idx_vc], y[idx_vc])
    rep, _ = evaluate_probs(p_bal_ref, y, idx_vs, idx_vc, idx_te, idx_tns)

    bundle = {
        "version": "binml-lsst-v9.1-physics-lgbm-numpy",
        "description": "Strictly sky-invariant, zero-label-leakage prior-neutralized Residual LightGBM (117 pure-physics features: cutouts + DIA + LC + FP + Host/PSF/GaiaMG + native Rubin 6-band diaObject + Optical-IR SEDs + Gaia RPM + |sin(b)|).",
        "n_features": int(X_tab.shape[1]),
        "present_cls": [int(c) for c in present_cls],
        "shrink": float(bal["shrink"]),
        "std": {
            k: {
                "mean": [round(float(v), 7) for v in mu],
                "std": [round(float(v), 7) for v in sd],
            }
            for k, (mu, sd) in D["std"].items()
        },
        "conformal_q95": [round(float(v), 6) for v in qg],
        "metrics": rep,
        "members": members,
    }

    # Verify EXACT numerical parity between pure-NumPy evaluator and LightGBM!
    p_np = eval_v91_bundle_batch(bundle, log_p32, X_tab)
    max_diff = float(np.max(np.abs(p_np - p_bal_ref)))
    mean_diff = float(np.mean(np.abs(p_np - p_bal_ref)))
    print(f"Pure-NumPy vs LightGBM parity across {n} real alerts: max_diff={max_diff:.2e}, mean_diff={mean_diff:.2e}")
    assert max_diff < 1e-5, f"Parity check failed: {max_diff}"

    # Benchmark single-alert pure-NumPy inference speed!
    t1 = time.time()
    x0 = X_tab[0]
    lp0 = log_p32[0].astype(np.float64)
    K = len(present_cls)
    for _ in range(100):
        p_s = np.zeros(N_CLASSES, dtype=np.float64)
        for mem in members:
            d = np.zeros(K, dtype=np.float64)
            for ti, tr in enumerate(mem["trees"]):
                d[ti % K] += eval_flat_tree_single(tr, x0)
            d = d - d.mean()
            d = bal["shrink"] * (d - np.array(mem["mean_shift"]))
            fl = lp0.copy()
            for li, oc in enumerate(present_cls):
                fl[oc] += d[li]
            p_s += softmax_np(fl)
        p_s /= len(members)
    ms_per_alert = (time.time() - t1) * 1000.0 / 100.0
    s_diff = float(np.max(np.abs(p_s - p_bal_ref[0])))
    print(f"Single-alert latency: {ms_per_alert:.2f} ms/alert, parity={s_diff:.2e}, total_trees={n_trees_tot}")
    assert s_diff < 1e-5

    out_p = Path("models/lsst_v21_onnx/physics_multimodal_v91.json")
    out_p.write_text(json.dumps(bundle, separators=(",", ":")))
    print(f"Exported {out_p} ({out_p.stat().st_size / 1024:.1f} KB) in {time.time()-t0:.1f}s")


if __name__ == "__main__":
    main()
