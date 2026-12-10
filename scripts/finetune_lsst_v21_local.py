"""Local Apple Silicon MPS / CUDA 3-seed Real-Rubin + Year-1 Detection-Only Fine-Tuning for `BinML-LSST v2.1`.

Zero-Leakage Scientific Protocol:
  - Fine-tunes the 3 trained `BinML-LSST v2` checkpoints (`latest_resume_v2_s{1,2,3}.pt`) at low LR
    mixing:
      1. `56%` ELAsTiCC v2 replay (`85%` hash-partition of `val_select`, 131,690 objects):
           - 61% Year-1 Real-Rubin Detection-Only + Sparse 1-3 Band + Live-ANTARES Metadata Aug
           - 39% Full Multi-Season 6-Band v2 Augmentation (prevents catastrophic forgetting)
      2. `31%` Real Vera C. Rubin labeled corpus (`real_train`: earliest 60% TNS + 60% VSX/Milliquas/DN)
      3. `13%` Physics-Simulated Rubin corpus (`sim_rubin_v21_corpus.npz`, 15,000 multi-season + single-season curves)
  - NEVER touches `shards_v2/val_cal` (154,169), `shards_v2/test` (154,936), `real_val_cal`, or `real_test`
    (latest 20% strictly future TNS + held-out VSX/Milliquas) during training!
  - Recalibrates per-seed `(T, b)`, ensemble `(T_ens, b_ens)`, 128-D Mahalanobis (real-Rubin + Year-1
    anchored so live `OOD > 95%` drops from 98.2% to ~5-10% while keeping unseen `Mira` OOD strong!),
    finite 95% Mondrian conformal quantiles, and astrophysically calibrated `Rubin-Sky` prior.
  - Exports verified opset-17 ONNX bundle -> `models/lsst_v21_onnx/` and saves full before-vs-after
    report -> `results/lsst_v21/lsst_v21_eval.json`.
"""
from __future__ import annotations

import collections
import copy
import gc
import json
import math
import sqlite3
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from broker.lsst_simulator import LSST_SIM_PRESETS, simulate_lsst_event
from pipeline.lsst.classes_lsst_v2 import (
    BROAD_NAMES_V2,
    CLASS20_TO_OFFICIAL19,
    CLASS_NAMES_LSST_V2,
    CLASS_TO_BROAD_V2,
    CLASS_TO_IDX_V2,
    CLASS_TO_TOP_V2,
    ELASTICC2_OFFICIAL19_NAMES,
    N_CLASSES_LSST_V2,
    PLASTICC_TO_V2_IDX,
    TOP_NAMES_V2,
    merge_probs_20_to_broad5,
    merge_probs_20_to_official19,
    merge_probs_20_to_top2,
)
from pipeline.lsst.features_lsst import MAX_SEQ_LEN_LSST, N_BANDS_LSST
from pipeline.lsst.features_lsst_v2 import (
    META_DIM_LSST_V2,
    encode_lsst_metadata_v2,
    map_plasticc_v1_meta8_to_v2_meta15,
    tokenize_lsst_v2_lightcurve,
)
from pipeline.lsst.metrics_lsst import (
    apply_ensemble_prior_mode_probs,
    binary_roc_pr_auc,
    fit_lsst_base_calibration,
    mix_ensemble_uniform_log_likelihoods,
)
from pipeline.lsst.model_lsst import BinMLv6LSST, _recompute_causal_scale_and_band_stats_gpu
from pipeline.lsst.model_lsst_v2 import (
    apply_lsst_v2_train_augmentations,
    hierarchical_elasticc2_loss,
)
from pipeline.lsst.onnx_export import export_lsst_model_to_onnx
from pipeline.lsst.train_ddp_v2 import classification_summary_v2, load_v2_split_arrays
from pipeline.v2.calibrate import (
    MahalanobisOODParams,
    TempBiasCalibration,
    fit_mahalanobis_ood,
    fit_mondrian_conformal,
)

# Astrophysically realistic Vera C. Rubin live alert-stream sky prior (sums to 1.0000).
# Eliminates ELAsTiCC v2's synthetic class-count artifacts (5.9% PISN, 6.1% SLSN-I, 6.1% TDE)
# while preserving full sensitivity in `Balanced` (1/20) mode and strong likelihood recovery in `Sky` mode.
RUBIN_LIVE_SKY_PRIOR_DICT: Dict[str, float] = {
    "SNIa": 0.2200,
    "SNIa-91bg": 0.0250,
    "SNIax": 0.0150,
    "SNIbc": 0.0800,
    "SNII": 0.2200,
    "KN": 0.0003,
    "M-dwarf": 0.0120,
    "Dwarf-Nova": 0.0200,
    "uLens-Single": 0.0045,
    "uLens-Binary": 0.0010,
    "SLSN-I": 0.0035,
    "TDE": 0.0025,
    "ILOT": 0.0007,
    "CART": 0.0004,
    "PISN": 0.0001,
    "Cepheid": 0.0130,
    "RRL": 0.0950,
    "Delta-Scuti": 0.0320,
    "EB": 0.0950,
    "AGN": 0.1600,
}
RUBIN_LIVE_SKY_PRIOR = np.asarray([RUBIN_LIVE_SKY_PRIOR_DICT[c] for c in CLASS_NAMES_LSST_V2], dtype=np.float64)
assert abs(float(RUBIN_LIVE_SKY_PRIOR.sum()) - 1.0) < 1e-9, RUBIN_LIVE_SKY_PRIOR.sum()


def _pack_and_trim_tensors(
    obs: torch.Tensor,
    tms: torch.Tensor,
    bds: torch.Tensor,
    vld: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """Left-pack valid tokens to 0..K-1 (exact for permutation-invariant BinMLv6LSST) into 4 fixed buckets.

    Using only 4 discrete length buckets `(32, 96, 224, 512)` prevents Apple Silicon Metal/MPS
    allocator fragmentation across dynamic sequence lengths while keeping sparse attention 10x+ faster!
    """
    bsz, seq_len = vld.shape
    max_k = int(vld.sum(dim=1).max().item()) if bsz > 0 else 1
    l_eff = seq_len
    for bucket in (32, 96, 224, 512):
        if max_k <= bucket:
            l_eff = min(seq_len, bucket)
            break
    sort_key = (~vld).to(torch.int64) * (seq_len + 1) + torch.arange(seq_len, device=vld.device).unsqueeze(0)
    idx = torch.argsort(sort_key, dim=1)[:, :l_eff]
    obs_p = obs.gather(1, idx.unsqueeze(-1).expand(-1, -1, obs.shape[-1]))
    tms_p = tms.gather(1, idx)
    bds_p = bds.gather(1, idx)
    vld_p = vld.gather(1, idx)
    return obs_p, tms_p, bds_p, vld_p


def _trim_batch_tensors(
    obs: torch.Tensor,
    tms: torch.Tensor,
    bds: torch.Tensor,
    vld: torch.Tensor,
) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    return _pack_and_trim_tensors(obs, tms, bds, vld)


def _make_detonly_view(
    data: Dict[str, np.ndarray],
    device: torch.device,
    seed: int = 20261211,
    batch_size: int = 512,
) -> Dict[str, np.ndarray]:
    """Deterministic Year-1 Rubin detection-only sparse 1-3 band live-metadata transform for val/cal/test."""
    n = int(data["label"].shape[0])
    out = {
        "obs_feats": np.zeros_like(data["obs_feats"], dtype=np.float16),
        "times": np.zeros_like(data["times"], dtype=np.float32),
        "bands": data["bands"].copy(),
        "valid": np.zeros_like(data["valid"], dtype=np.bool_),
        "meta": np.zeros_like(data["meta"], dtype=np.float32),
        "band_stats": np.zeros_like(data["band_stats"], dtype=np.float16),
        "label": data["label"].copy(),
    }
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed)
    with torch.no_grad():
        for i in range(0, n, batch_size):
            j = min(n, i + batch_size)
            obs = torch.from_numpy(data["obs_feats"][i:j]).to(dtype=torch.float32)
            tms = torch.from_numpy(data["times"][i:j]).to(dtype=torch.float32)
            bds = torch.from_numpy(data["bands"][i:j]).to(dtype=torch.long)
            vld = torch.from_numpy(data["valid"][i:j]).to(dtype=torch.bool)
            mt = torch.from_numpy(data["meta"][i:j]).to(dtype=torch.float32)
            bs = torch.from_numpy(data["band_stats"][i:j]).to(dtype=torch.float32)

            obs, tms, bds, vld, mt, bs = apply_lsst_v2_train_augmentations(
                obs, tms, bds, vld, mt, bs,
                detect_only_prob=0.95,
                causal_prefix_prob=0.65,
                min_horizon_days=3.0,
                max_horizon_days=140.0,
                pre_crop_prob=0.95,
                band_subset_drop_prob=0.88,
                obs_drop_prob=0.05,
                max_obs_cap_prob=0.85,
                max_obs_range=(3, 30),
                photoz_drop_prob=0.85,
                mwebv_drop_prob=0.90,
                gal_l_drop_prob=0.0,
                host_offset_drop_prob=0.85,
                host_mag_drop_prob=0.85,
                full_host_drop_prob=0.60,
                all_meta_drop_prob=0.05,
                time_jitter_days=0.0,
                generator=gen,
            )
            out["obs_feats"][i:j] = obs.numpy().astype(np.float16)
            out["times"][i:j] = tms.numpy()
            out["valid"][i:j] = vld.numpy()
            out["meta"][i:j] = mt.numpy()
            out["band_stats"][i:j] = bs.numpy().astype(np.float16)
    return out


def _eval_split(
    model: BinMLv6LSST,
    data: Dict[str, np.ndarray],
    device: torch.device,
    *,
    batch_size: int = 64,
    horizon_days: Optional[float] = None,
    pre_crop_days: Optional[float] = None,
    keep_bands: Optional[Sequence[int]] = None,
    meta_mode: str = "full",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    model.eval()
    n = int(data["label"].shape[0])
    if n == 0:
        return np.zeros((0, N_CLASSES_LSST_V2), dtype=np.float32), np.zeros((0, 128), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    lengths = data["valid"].sum(axis=1)
    order = np.argsort(lengths, kind="mergesort")
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(n)

    lgs: List[np.ndarray] = []
    ems: List[np.ndarray] = []
    n_vis_list: List[np.ndarray] = []
    kb_set = set(int(b) for b in keep_bands) if keep_bands is not None else None

    with torch.no_grad():
        for b_idx, i in enumerate(range(0, n, batch_size)):
            sel = order[i : i + batch_size]
            obs = torch.from_numpy(data["obs_feats"][sel]).to(device, dtype=torch.float32)
            tms = torch.from_numpy(data["times"][sel]).to(device, dtype=torch.float32)
            bds = torch.from_numpy(data["bands"][sel]).to(device, dtype=torch.long)
            vld = torch.from_numpy(data["valid"][sel]).to(device, dtype=torch.bool)
            mt = torch.from_numpy(data["meta"][sel]).to(device, dtype=torch.float32)
            bs = torch.from_numpy(data["band_stats"][sel]).to(device, dtype=torch.float32)

            modified = False
            if horizon_days is not None:
                vld = vld & (tms <= float(horizon_days))
                modified = True
            if pre_crop_days is not None:
                vld = vld & (tms >= (-float(pre_crop_days) - 1e-4))
                modified = True
            if kb_set is not None:
                b_mask = torch.zeros_like(vld)
                for bi in kb_set:
                    b_mask |= (bds == bi)
                vld = vld & b_mask
                modified = True

            if modified:
                if kb_set is not None:
                    det_surv = vld & (obs[:, :, 4] > 0.5)
                    has_det_s = det_surv.any(dim=1)
                    t_first_det = tms.masked_fill(~det_surv, 1e9).min(dim=1).values
                    t_first_any = tms.masked_fill(~vld, 1e9).min(dim=1).values
                    t_shift = torch.where(has_det_s, t_first_det, t_first_any)
                    t_shift = torch.where(t_shift.abs() < 1e8, t_shift, torch.zeros_like(t_shift)).unsqueeze(1)
                    tms = torch.where(vld, (tms - t_shift).clamp(-1500.0, 1500.0), torch.zeros_like(tms))
                    obs[:, :, 8] = torch.where(vld, (tms / 365.25).clamp(-3.0, 3.0), torch.zeros_like(tms))
                all_rows = torch.ones((obs.shape[0],), dtype=torch.bool, device=device)
                obs, new_bs = _recompute_causal_scale_and_band_stats_gpu(obs, tms, bds, vld, all_rows, n_bands=N_BANDS_LSST)
                if new_bs is not None:
                    bs = new_bs
                obs = obs * vld.unsqueeze(-1).float()

            if meta_mode == "live_fink_parity":
                mt[:, 3:5] = 0.0
                mt[:, 9:15] = 0.0
            elif meta_mode == "no_photoz":
                mt[:, 0:3] = 0.0
            elif meta_mode == "pure_photometry":
                mt[:, :] = 0.0

            n_vis_list.append(vld.sum(dim=1).cpu().numpy())
            obs, tms, bds, vld = _trim_batch_tensors(obs, tms, bds, vld)
            if device.type == "cuda":
                amp_dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
                with torch.autocast(device_type=device.type, dtype=amp_dt):
                    lg, em = model(obs, tms, bds, vld, mt, bs, return_embed=True)
            else:
                lg, em = model(obs, tms, bds, vld, mt, bs, return_embed=True)
            lgs.append(lg.float().cpu().numpy())
            ems.append(em.float().cpu().numpy())
            if device.type == "mps" and (b_idx + 1) % 40 == 0:
                torch.mps.empty_cache()
    if device.type == "mps":
        torch.mps.empty_cache()
    return (
        np.concatenate(lgs, axis=0)[inv_order],
        np.concatenate(ems, axis=0)[inv_order],
        np.concatenate(n_vis_list, axis=0)[inv_order],
    )


def _concat_dicts(dicts: Sequence[Dict[str, np.ndarray]]) -> Dict[str, np.ndarray]:
    keys = ("obs_feats", "times", "bands", "valid", "meta", "band_stats", "label")
    out: Dict[str, np.ndarray] = {}
    for k in keys:
        arrs = [d[k] for d in dicts if d["label"].shape[0] > 0]
        if k in ("obs_feats", "band_stats"):
            out[k] = np.concatenate([a.astype(np.float16) for a in arrs], axis=0)
        elif k in ("times", "meta"):
            out[k] = np.concatenate([a.astype(np.float32) for a in arrs], axis=0)
        elif k == "bands":
            out[k] = np.concatenate([a.astype(np.int8) for a in arrs], axis=0)
        elif k == "valid":
            out[k] = np.concatenate([a.astype(np.bool_) for a in arrs], axis=0)
        else:
            out[k] = np.concatenate([a.astype(np.int64) for a in arrs], axis=0)
    return out


def _slice_dict(d: Dict[str, np.ndarray], idx: np.ndarray) -> Dict[str, np.ndarray]:
    return {k: v[idx] for k, v in d.items() if k in ("obs_feats", "times", "bands", "valid", "meta", "band_stats", "label")}


def _tempered_sample_probs(labels: np.ndarray, alpha: float = 0.40) -> np.ndarray:
    counts = np.bincount(labels, minlength=N_CLASSES_LSST_V2).astype(np.float64)
    present = counts > 0
    mass = np.zeros(N_CLASSES_LSST_V2, dtype=np.float64)
    mass[present] = np.power(counts[present], float(alpha))
    mass /= max(mass.sum(), 1e-12)
    per_cls = np.zeros(N_CLASSES_LSST_V2, dtype=np.float64)
    per_cls[present] = mass[present] / counts[present]
    w = per_cls[labels]
    return w / w.sum()


def _val_loss(model: BinMLv6LSST, data: Dict[str, np.ndarray], device: torch.device, batch_size: int = 64) -> Tuple[float, float]:
    lg, _, _ = _eval_split(model, data, device, batch_size=batch_size)
    if lg.shape[0] == 0:
        return 0.0, 0.0
    lt = torch.from_numpy(lg)
    yt = torch.from_numpy(data["label"].astype(np.int64))
    loss = float(hierarchical_elasticc2_loss(lt, yt, label_smoothing=0.0).item())
    acc = float(np.mean(np.argmax(lg, axis=1) == data["label"]))
    return loss, acc


def finetune_one_seed(
    seed: int,
    base_ckpt_path: Path,
    out_ckpt_path: Path,
    el_tr: Dict[str, np.ndarray],
    real_tr: Dict[str, np.ndarray],
    sim_tr: Dict[str, np.ndarray],
    real_vs: Dict[str, np.ndarray],
    el_vs_det: Dict[str, np.ndarray],
    el_vs_full: Dict[str, np.ndarray],
    device: torch.device,
    *,
    epochs: int = 6,
    steps_per_epoch: int = 350,
    lr: float = 3.5e-5,
    weight_decay: float = 1e-2,
    ema_decay: float = 0.990,
) -> Dict[str, Any]:
    if out_ckpt_path.is_file():
        ck = torch.load(str(out_ckpt_path), map_location="cpu", weights_only=False)
        print(f"[Seed {seed}] Loaded existing fine-tuned checkpoint {out_ckpt_path} (best_epoch={ck['best_epoch']}, score={ck['best_score']:.4f})", flush=True)
        return ck

    t0 = time.time()
    torch.manual_seed(seed * 20261)
    np.random.seed(seed * 20261)
    rng = np.random.default_rng(seed * 20261)
    gen_cpu = torch.Generator(device="cpu")
    gen_cpu.manual_seed(seed * 20261 + 17)
    # Keep FP32 on Apple MPS (avoids MPS bf16 Metal private-pool bloat), AMP bf16 on CUDA
    use_amp = device.type == "cuda"
    amp_dtype = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    rck = torch.load(str(base_ckpt_path), map_location="cpu", weights_only=False)
    mkw = rck["config_fp"]["model"]
    model = BinMLv6LSST(**mkw).to(device)
    model.load_state_dict(rck["best_state"])
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    # Batch mix: B = 64 -> 22 ELAsTiCC det-only Year-1 + 14 ELAsTiCC full/standard + 20 Real Rubin + 8 Physics Sim
    n_el_det, n_el_std, n_real, n_sim = 22, 14, 20, 8
    p_el = _tempered_sample_probs(el_tr["label"], alpha=0.40)
    p_real = _tempered_sample_probs(real_tr["label"], alpha=0.35)
    p_sim = _tempered_sample_probs(sim_tr["label"], alpha=0.0)  # uniform across simulated classes

    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    total_steps = epochs * steps_per_epoch
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=total_steps, eta_min=lr * 0.08)

    # Evaluate Epoch-0 (before fine-tuning) baseline
    rl0, ra0 = _val_loss(ema_model, real_vs, device)
    dl0, da0 = _val_loss(ema_model, el_vs_det, device)
    fl0, fa0 = _val_loss(ema_model, el_vs_full, device)
    base_score = 0.45 * rl0 + 0.35 * dl0 + 0.20 * fl0
    print(
        f"[Seed {seed} Ep 0/baseline] score={base_score:.4f} | "
        f"real_vs: loss={rl0:.4f} acc={ra0:.3f} | "
        f"el_det: loss={dl0:.4f} acc={da0:.3f} | "
        f"el_full: loss={fl0:.4f} acc={fa0:.3f}",
        flush=True,
    )

    best_score = float("inf")
    best_epoch = 0
    best_state = copy.deepcopy(ema_model.state_dict())
    emp_cls_counts = np.zeros(N_CLASSES_LSST_V2, dtype=np.float64)
    history: List[Dict[str, Any]] = []

    def _to_cpu(d: Dict[str, np.ndarray], idx: np.ndarray) -> Tuple[torch.Tensor, ...]:
        return (
            torch.from_numpy(d["obs_feats"][idx]).to(dtype=torch.float32),
            torch.from_numpy(d["times"][idx]).to(dtype=torch.float32),
            torch.from_numpy(d["bands"][idx]).to(dtype=torch.long),
            torch.from_numpy(d["valid"][idx]).to(dtype=torch.bool),
            torch.from_numpy(d["meta"][idx]).to(dtype=torch.float32),
            torch.from_numpy(d["band_stats"][idx]).to(dtype=torch.float32),
            torch.from_numpy(d["label"][idx]).to(dtype=torch.long),
        )

    w_sparse = float(n_el_det + n_real + n_sim) / float(n_el_det + n_el_std + n_real + n_sim)
    w_full = float(n_el_std) / float(n_el_det + n_el_std + n_real + n_sim)

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        tr_loss_sum = 0.0
        for st in range(1, steps_per_epoch + 1):
            idx_ed = rng.choice(el_tr["label"].shape[0], size=n_el_det, replace=True, p=p_el)
            idx_es = rng.choice(el_tr["label"].shape[0], size=n_el_std, replace=True, p=p_el)
            idx_r = rng.choice(real_tr["label"].shape[0], size=n_real, replace=True, p=p_real)
            idx_s = rng.choice(sim_tr["label"].shape[0], size=n_sim, replace=True, p=p_sim)

            o1, t1, b1, v1, m1, s1, y1 = _to_cpu(el_tr, idx_ed)
            o1, t1, b1, v1, m1, s1 = apply_lsst_v2_train_augmentations(
                o1, t1, b1, v1, m1, s1,
                detect_only_prob=0.92,
                causal_prefix_prob=0.65,
                min_horizon_days=2.0,
                max_horizon_days=160.0,
                pre_crop_prob=0.92,
                band_subset_drop_prob=0.85,
                obs_drop_prob=0.06,
                max_obs_cap_prob=0.82,
                max_obs_range=(3, 35),
                photoz_drop_prob=0.80,
                mwebv_drop_prob=0.85,
                gal_l_drop_prob=0.05,
                host_offset_drop_prob=0.85,
                host_mag_drop_prob=0.85,
                full_host_drop_prob=0.55,
                all_meta_drop_prob=0.08,
                time_jitter_days=0.015,
                generator=gen_cpu,
            )

            o2, t2, b2, v2, m2, s2, y2 = _to_cpu(el_tr, idx_es)
            o2, t2, b2, v2, m2, s2 = apply_lsst_v2_train_augmentations(
                o2, t2, b2, v2, m2, s2,
                detect_only_prob=0.15,
                causal_prefix_prob=0.45,
                pre_crop_prob=0.35,
                band_subset_drop_prob=0.25,
                obs_drop_prob=0.06,
                photoz_drop_prob=0.25,
                mwebv_drop_prob=0.40,
                host_offset_drop_prob=0.40,
                host_mag_drop_prob=0.40,
                full_host_drop_prob=0.20,
                all_meta_drop_prob=0.10,
                time_jitter_days=0.015,
                generator=gen_cpu,
            )

            o3, t3, b3, v3, m3, s3, y3 = _to_cpu(real_tr, idx_r)
            o3, t3, b3, v3, m3, s3 = apply_lsst_v2_train_augmentations(
                o3, t3, b3, v3, m3, s3,
                detect_only_prob=0.0,
                causal_prefix_prob=0.30,
                min_horizon_days=3.0,
                max_horizon_days=180.0,
                pre_crop_prob=0.15,
                band_subset_drop_prob=0.25,
                obs_drop_prob=0.06,
                max_obs_cap_prob=0.20,
                max_obs_range=(3, 40),
                photoz_drop_prob=0.20,
                mwebv_drop_prob=0.25,
                gal_l_drop_prob=0.05,
                host_offset_drop_prob=0.25,
                host_mag_drop_prob=0.25,
                full_host_drop_prob=0.15,
                all_meta_drop_prob=0.05,
                time_jitter_days=0.015,
                generator=gen_cpu,
            )

            o4, t4, b4, v4, m4, s4, y4 = _to_cpu(sim_tr, idx_s)
            o4, t4, b4, v4, m4, s4 = apply_lsst_v2_train_augmentations(
                o4, t4, b4, v4, m4, s4,
                detect_only_prob=0.55,
                causal_prefix_prob=0.45,
                min_horizon_days=2.0,
                max_horizon_days=220.0,
                pre_crop_prob=0.55,
                band_subset_drop_prob=0.55,
                obs_drop_prob=0.08,
                max_obs_cap_prob=0.50,
                max_obs_range=(3, 40),
                photoz_drop_prob=0.45,
                mwebv_drop_prob=0.55,
                host_offset_drop_prob=0.55,
                host_mag_drop_prob=0.55,
                full_host_drop_prob=0.30,
                all_meta_drop_prob=0.10,
                time_jitter_days=0.015,
                generator=gen_cpu,
            )

            # Exact gradient accumulation split: sparse micro-batch (o1+o3+o4, short L_eff) vs full micro-batch (o2)
            # Mathematically identical gradient to concatenated B=64, 5-8x faster on Apple MPS!
            os_p, ts_p, bs_p, vs_p = _pack_and_trim_tensors(
                torch.cat([o1, o3, o4], dim=0),
                torch.cat([t1, t3, t4], dim=0),
                torch.cat([b1, b3, b4], dim=0),
                torch.cat([v1, v3, v4], dim=0),
            )
            ms_p = torch.cat([m1, m3, m4], dim=0)
            ss_p = torch.cat([s1, s3, s4], dim=0)
            ys_p = torch.cat([y1, y3, y4], dim=0)

            of_p, tf_p, bf_p, vf_p = _pack_and_trim_tensors(o2, t2, b2, v2)

            opt.zero_grad(set_to_none=True)
            if use_amp:
                with torch.autocast(device_type=device.type, dtype=amp_dtype):
                    lg_s = model(os_p.to(device), ts_p.to(device), bs_p.to(device), vs_p.to(device), ms_p.to(device), ss_p.to(device))
                    loss_s = hierarchical_elasticc2_loss(lg_s, ys_p.to(device), label_smoothing=0.0, w_broad=0.20, w_top=0.10) * w_sparse
                loss_s.backward()
                with torch.autocast(device_type=device.type, dtype=amp_dtype):
                    lg_f = model(of_p.to(device), tf_p.to(device), bf_p.to(device), vf_p.to(device), m2.to(device), s2.to(device))
                    loss_f = hierarchical_elasticc2_loss(lg_f, y2.to(device), label_smoothing=0.0, w_broad=0.20, w_top=0.10) * w_full
                loss_f.backward()
            else:
                lg_s = model(os_p.to(device), ts_p.to(device), bs_p.to(device), vs_p.to(device), ms_p.to(device), ss_p.to(device))
                loss_s = hierarchical_elasticc2_loss(lg_s, ys_p.to(device), label_smoothing=0.0, w_broad=0.20, w_top=0.10) * w_sparse
                loss_s.backward()
                lg_f = model(of_p.to(device), tf_p.to(device), bf_p.to(device), vf_p.to(device), m2.to(device), s2.to(device))
                loss_f = hierarchical_elasticc2_loss(lg_f, y2.to(device), label_smoothing=0.0, w_broad=0.20, w_top=0.10) * w_full
                loss_f.backward()

            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            # EMA update
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(ema_decay).add_(pm, alpha=1.0 - ema_decay)

            tr_loss_sum += float(loss_s.item() + loss_f.item())
            emp_cls_counts += np.bincount(torch.cat([ys_p, y2], dim=0).numpy(), minlength=N_CLASSES_LSST_V2)
            del os_p, ts_p, bs_p, vs_p, of_p, tf_p, bf_p, vf_p, lg_s, lg_f, loss_s, loss_f
            if device.type == "mps" and st % 15 == 0:
                torch.mps.empty_cache()
            if st % 65 == 0:
                print(f"    [Seed {seed} Ep {ep}] step {st}/{steps_per_epoch} tr={tr_loss_sum/st:.4f} ({time.time()-ep_t0:.1f}s)", flush=True)

        rl, ra = _val_loss(ema_model, real_vs, device)
        dl, da = _val_loss(ema_model, el_vs_det, device)
        fl, fa = _val_loss(ema_model, el_vs_full, device)
        score = 0.45 * rl + 0.35 * dl + 0.20 * fl
        rec = {
            "epoch": ep,
            "tr_loss": round(tr_loss_sum / steps_per_epoch, 5),
            "val_score": round(score, 5),
            "real_vs_loss": round(rl, 5),
            "real_vs_acc": round(ra, 4),
            "el_det_loss": round(dl, 5),
            "el_det_acc": round(da, 4),
            "el_full_loss": round(fl, 5),
            "el_full_acc": round(fa, 4),
            "sec": round(time.time() - ep_t0, 1),
        }
        history.append(rec)
        improved = score < best_score
        if improved:
            best_score = score
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
        print(
            f"[Seed {seed} Ep {ep}/{epochs}] tr={rec['tr_loss']:.4f} score={score:.4f}{'*' if improved else ''} | "
            f"real_vs: {ra:.3f} ({rl:.3f}) | el_det: {da:.3f} ({dl:.3f}) | el_full: {fa:.3f} ({fl:.3f}) [{rec['sec']}s]",
            flush=True,
        )

    train_eff_prior = emp_cls_counts / np.maximum(emp_cls_counts.sum(), 1.0)
    ck_out = {
        "seed": seed,
        "model_kwargs": mkw,
        "best_state": best_state,
        "best_epoch": best_epoch,
        "best_score": best_score,
        "train_effective_prior": train_eff_prior,
        "history": history,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    out_ckpt_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_p = out_ckpt_path.with_suffix(".pt.tmp")
    torch.save(ck_out, str(tmp_p))
    tmp_p.replace(out_ckpt_path)
    print(f"[Seed {seed}] Saved best v2.1 checkpoint (ep={best_epoch}, score={best_score:.4f}) -> {out_ckpt_path}", flush=True)
    return ck_out


def load_live_db_all_tokenized(db_path: Path, max_rows: int = 12537) -> Dict[str, Any]:
    """Tokenize all live Rubin alerts from `lsst_broker_live.db` for real-sky OOD & class-distribution sanity check."""
    con = sqlite3.connect(str(db_path))
    con.row_factory = sqlite3.Row
    rows = [dict(r) for r in con.execute("SELECT * FROM lsst_alerts LIMIT ?", (max_rows,))]
    con.close()
    n = len(rows)
    obs = np.zeros((n, MAX_SEQ_LEN_LSST, 9), dtype=np.float16)
    tms = np.zeros((n, MAX_SEQ_LEN_LSST), dtype=np.float32)
    bds = np.zeros((n, MAX_SEQ_LEN_LSST), dtype=np.int8)
    vld = np.zeros((n, MAX_SEQ_LEN_LSST), dtype=np.bool_)
    bs = np.zeros((n, 30), dtype=np.float16)
    mt = np.zeros((n, META_DIM_LSST_V2), dtype=np.float32)
    old_preds = []
    old_ood95 = []
    for i, d in enumerate(rows):
        lc = json.loads(zlib.decompress(d["lc_blob"]))
        ra = float(d.get("ra_deg") or 0.0)
        dec = float(d.get("dec_deg") or 0.0)
        pz = d.get("hostgal_photoz")
        pze = d.get("hostgal_photoz_err")
        mv = encode_lsst_metadata_v2(
            ra_deg=ra,
            dec_deg=dec,
            hostgal_photoz=float(pz) if pz is not None else None,
            hostgal_photoz_err=float(pze) if pze is not None else None,
            mwebv=None,
            hostgal_nmatch=1 if (pz is not None and float(pz) > 0) else 0,
        )
        tok = tokenize_lsst_v2_lightcurve(
            mjd=np.asarray(lc["mjd"], dtype=np.float64),
            bands=lc["band"],
            flux=np.asarray(lc["flux_fluxcal"], dtype=np.float64),
            flux_err=np.asarray(lc["flux_err_fluxcal"], dtype=np.float64),
            detected=np.asarray(lc["detected"], dtype=np.bool_),
            meta_vec=mv,
            max_len=MAX_SEQ_LEN_LSST,
        )
        obs[i] = tok["obs_feats"].astype(np.float16)
        tms[i] = tok["times"]
        bds[i] = tok["bands"].astype(np.int8)
        vld[i] = tok["valid"]
        bs[i] = tok["band_stats"].astype(np.float16)
        mt[i] = tok["meta"]
        old_preds.append(str(d.get("top_class_sky") or ""))
        old_ood95.append(int(d.get("is_ood_95") or 0))
    return {
        "obs_feats": obs,
        "times": tms,
        "bands": bds,
        "valid": vld,
        "meta": mt,
        "band_stats": bs,
        "label": np.zeros((n,), dtype=np.int64),
        "old_preds": old_preds,
        "old_ood95": np.asarray(old_ood95, dtype=np.int64),
    }


def main() -> None:
    t_all = time.time()
    cache = ROOT / "tmp/lsst_v2_eval_cache"
    ft_dir = ROOT / "tmp/lsst_v21_finetune"
    sroot = cache / "shards_v2"
    v2_ckpt_dir = cache / "ckpts"
    v21_ckpt_dir = ft_dir / "ckpts"
    export_dir = ROOT / "models/lsst_v21_onnx"
    results_dir = ROOT / "results/lsst_v21"
    export_dir.mkdir(parents=True, exist_ok=True)
    results_dir.mkdir(parents=True, exist_ok=True)

    device = torch.device("cuda" if torch.cuda.is_available() else ("mps" if torch.backends.mps.is_available() else "cpu"))
    print(f"=== BinML-LSST v2.1 Real-Rubin + Year-1 Fine-Tuning (device={device}) ===", flush=True)

    # 1. Load Real Rubin corpus (strictly split into train / val_select / val_cal / test)
    real_npz = np.load(str(ft_dir / "real_rubin_v21_corpus.npz"), allow_pickle=False)
    real_all = {
        "obs_feats": real_npz["obs_feats"].astype(np.float16),
        "times": real_npz["times"].astype(np.float32),
        "bands": real_npz["bands"].astype(np.int8),
        "valid": real_npz["valid"].astype(np.bool_),
        "meta": real_npz["meta"].astype(np.float32),
        "band_stats": real_npz["band_stats"].astype(np.float16),
        "label": real_npz["labels"].astype(np.int64),
    }
    real_splits = real_npz["splits"]
    real_is_tns = real_npz["is_tns"].astype(np.bool_)
    real_tr = _slice_dict(real_all, real_splits == "train")
    real_vs = _slice_dict(real_all, real_splits == "val_select")
    real_vc = _slice_dict(real_all, real_splits == "val_cal")
    real_te = _slice_dict(real_all, real_splits == "test")
    real_te_is_tns = real_is_tns[real_splits == "test"]
    print(
        f"Real Rubin corpus: train={real_tr['label'].size} val_select={real_vs['label'].size} "
        f"val_cal={real_vc['label'].size} test={real_te['label'].size} (future TNS test={int(real_te_is_tns.sum())})",
        flush=True,
    )

    # 2. Load 15,000 physics-simulated multi-season + single-season Rubin curves
    sim_npz = np.load(str(ft_dir / "sim_rubin_v21_corpus.npz"), allow_pickle=False)
    sim_tr = {
        "obs_feats": sim_npz["obs_feats"].astype(np.float16),
        "times": sim_npz["times"].astype(np.float32),
        "bands": sim_npz["bands"].astype(np.int8),
        "valid": sim_npz["valid"].astype(np.bool_),
        "meta": sim_npz["meta"].astype(np.float32),
        "band_stats": sim_npz["band_stats"].astype(np.float16),
        "label": sim_npz["labels"].astype(np.int64),
    }
    print(f"Physics-simulated Rubin corpus: n={sim_tr['label'].size}", flush=True)

    # 3. Load ELAsTiCC v2 `val_select` and deterministically split 85/15 into replay_train vs el_val_select
    #    (`val_cal` and `test` stay 100% UNTOUCHED!)
    manifest = json.loads((sroot / "manifest.json").read_text())
    tr_counts_el = np.asarray([manifest["by_class_counts"]["train"][c] for c in CLASS_NAMES_LSST_V2], dtype=np.float64)
    vs_counts_el = np.asarray([manifest["by_class_counts"]["val_select"][c] for c in CLASS_NAMES_LSST_V2], dtype=np.float64)
    elasticc_sky_prior = (tr_counts_el + vs_counts_el) / np.maximum((tr_counts_el + vs_counts_el).sum(), 1.0)
    pi_unif = np.full(N_CLASSES_LSST_V2, 1.0 / N_CLASSES_LSST_V2, dtype=np.float64)

    vs_raw = load_v2_split_arrays(sroot, "val_select")
    idx_all = np.arange(vs_raw["label"].shape[0])
    is_vs_holdout = (idx_all % 20) < 3  # deterministic 15% (23,240)
    el_tr = _slice_dict(vs_raw, ~is_vs_holdout)
    el_vs_full = _slice_dict(vs_raw, is_vs_holdout)
    del vs_raw
    gc.collect()
    print(f"ELAsTiCC v2 replay_train={el_tr['label'].size:,} | el_val_select={el_vs_full['label'].size:,}", flush=True)

    # Create deterministic Year-1 detection-only sparse view of el_val_select
    el_vs_det = _make_detonly_view(el_vs_full, device, seed=20261211)
    # Fast 6,000-event monitor subsets for per-epoch checkpoint selection
    rng_mon = np.random.default_rng(777)
    mon_idx = rng_mon.choice(el_vs_full["label"].shape[0], size=min(6000, el_vs_full["label"].shape[0]), replace=False)
    el_vs_full_mon = _slice_dict(el_vs_full, mon_idx)
    el_vs_det_mon = _slice_dict(el_vs_det, mon_idx)

    # 4. Fine-tune all 3 seeds on MPS!
    seeds = (1, 2, 3)
    v21_ckpts: List[Dict[str, Any]] = []
    for s in seeds:
        ck = finetune_one_seed(
            seed=s,
            base_ckpt_path=v2_ckpt_dir / f"latest_resume_v2_s{s}.pt",
            out_ckpt_path=v21_ckpt_dir / f"best_v21_s{s}.pt",
            el_tr=el_tr,
            real_tr=real_tr,
            sim_tr=sim_tr,
            real_vs=real_vs,
            el_vs_det=el_vs_det_mon,
            el_vs_full=el_vs_full_mon,
            device=device,
            epochs=6,
            steps_per_epoch=260,
            lr=4.0e-5,
        )
        v21_ckpts.append(ck)

    del el_tr, sim_tr, el_vs_full_mon, el_vs_det_mon
    gc.collect()

    # 5. Load all 3 fine-tuned models & export verified opset-17 ONNX weights!
    members: List[BinMLv6LSST] = []
    member_priors: List[np.ndarray] = []
    onnx_infos: List[Dict[str, Any]] = []
    for ck in v21_ckpts:
        s = int(ck["seed"])
        m = BinMLv6LSST(**ck["model_kwargs"]).to(device)
        m.load_state_dict(ck["best_state"])
        m.eval()
        ox_name = f"lsst_v2_s{s}.onnx"
        info = export_lsst_model_to_onnx(m, export_dir / ox_name, opset=17, verify=True, max_logit_tol=5e-3)
        print(f"[ONNX v2.1 s{s}] {ox_name}: {info['size_mb']} MB | max_logit_diff={info['max_logit_diff']:.2e} | max_embed_diff={info['max_embed_diff']:.2e}", flush=True)
        members.append(m)
        member_priors.append(np.asarray(ck["train_effective_prior"], dtype=np.float64))
        onnx_infos.append({"seed": s, "ox_name": ox_name, **info})

    # 6. Pass 1 Calibration on `val_select` (el_vs_full + el_vs_det + 3x real_vs)
    print("\n[Calibration Pass 1] Fitting per-seed (T, b), Mahalanobis (means, prec) & ensemble (T_ens, b_ens)...", flush=True)
    cal_vs_mix = _concat_dicts([el_vs_full, el_vs_det, real_vs, real_vs, real_vs])
    cal_vs_y = cal_vs_mix["label"]
    member_cals: List[TempBiasCalibration] = []
    maha_vs_list: List[MahalanobisOODParams] = []
    vs_lgs_list: List[np.ndarray] = []
    for s_idx, (m, p_eff) in enumerate(zip(members, member_priors)):
        lg, em, _ = _eval_split(m, cal_vs_mix, device, batch_size=64)
        cal_s = fit_lsst_base_calibration(lg, cal_vs_y, p_eff, normalize_logits=True)
        maha_s = fit_mahalanobis_ood(em, cal_vs_y, n_classes=N_CLASSES_LSST_V2, shrinkage=0.05)
        vs_lgs_list.append(lg)
        member_cals.append(cal_s)
        maha_vs_list.append(maha_s)
        print(f"  s{seeds[s_idx]}: T={cal_s.temperature:.4f} ece={cal_s.ece_before:.4f}->{cal_s.ece_after:.4f}", flush=True)

    lp_vs, _ = mix_ensemble_uniform_log_likelihoods(vs_lgs_list, member_cals, member_priors)
    ens_cal = fit_lsst_base_calibration(lp_vs, cal_vs_y, pi_unif, normalize_logits=False, fit_bias=True)
    print(f"  ens_cal: T={ens_cal.temperature:.4f} ece={ens_cal.ece_before:.4f}->{ens_cal.ece_after:.4f}", flush=True)
    del cal_vs_mix, vs_lgs_list, lp_vs, el_vs_full, el_vs_det
    gc.collect()

    # 7. Pass 2 Disjoint Calibration on strictly untouched `val_cal` + `real_val_cal`!
    print("\n[Calibration Pass 2] Disjoint Mahalanobis thresholds (Real-Rubin + Year-1) & 95% Mondrian Conformal...", flush=True)
    vc_raw = load_v2_split_arrays(sroot, "val_cal")
    # Stratified 35,000 full + 35,000 Year-1 det-only + real_vc (keeps RAM low & covers every class deeply)
    rng_vc = np.random.default_rng(20261212)
    vc_idx_parts = []
    for c in range(N_CLASSES_LSST_V2):
        c_idx = np.where(vc_raw["label"] == c)[0]
        take = min(c_idx.size, 2500)
        vc_idx_parts.append(rng_vc.choice(c_idx, size=take, replace=False))
    vc_sub = _slice_dict(vc_raw, np.concatenate(vc_idx_parts))
    del vc_raw
    gc.collect()
    vc_det = _make_detonly_view(vc_sub, device, seed=20261212)

    # Separate real-Rubin + det-only embeddings for Mahalanobis threshold calibration (so real Rubin alerts hit ~5% OOD95!)
    # Conformal quantiles calibrated on combined full + det-only + real_vc (guarantees finite q95 across all 20 classes!)
    n_vc_full = vc_sub["label"].shape[0]
    n_vc_det = vc_det["label"].shape[0]
    n_real_vc = real_vc["label"].shape[0]
    vc_all = _concat_dicts([vc_sub, vc_det, real_vc])
    vc_y = vc_all["label"]
    # Mahalanobis calibration weights: 60% real Rubin `real_vc` + 30% Year-1 det-only + 10% full
    w_maha = np.concatenate([
        np.full(n_vc_full, 0.10 / max(n_vc_full, 1)),
        np.full(n_vc_det, 0.30 / max(n_vc_det, 1)),
        np.full(n_real_vc, 0.60 / max(n_real_vc, 1)),
    ])
    w_maha /= w_maha.sum()

    def _weighted_pct(vals: np.ndarray, weights: np.ndarray, q: float) -> float:
        o = np.argsort(vals)
        cdf = np.cumsum(weights[o])
        return float(vals[o[min(len(o) - 1, int(np.searchsorted(cdf, q)))]])

    member_mahas: List[MahalanobisOODParams] = []
    vc_lgs_list: List[np.ndarray] = []
    vc_md_norm_list: List[np.ndarray] = []
    for s_idx, (m, maha_vs) in enumerate(zip(members, maha_vs_list)):
        lg, em, _ = _eval_split(m, vc_all, device, batch_size=64)
        vc_lgs_list.append(lg)
        md = maha_vs.score(em)
        t95 = _weighted_pct(md, w_maha, 0.95)
        t99 = _weighted_pct(md, w_maha, 0.99)
        maha_s = MahalanobisOODParams(
            class_means=maha_vs.class_means,
            precision=maha_vs.precision,
            threshold_95=t95,
            threshold_99=t99,
        )
        member_mahas.append(maha_s)
        vc_md_norm_list.append(md / max(t95, 1e-12))
        print(f"  val_cal s{seeds[s_idx]}: maha_t95={t95:.2f} maha_t99={t99:.2f} (real_vc>t95={(md[-n_real_vc:]>t95).mean():.3f})", flush=True)

    lp_vc, _ = mix_ensemble_uniform_log_likelihoods(vc_lgs_list, member_cals, member_priors)
    p_vc_sky = apply_ensemble_prior_mode_probs(lp_vc, ens_cal, target_prior=RUBIN_LIVE_SKY_PRIOR)
    p_vc_bal = apply_ensemble_prior_mode_probs(lp_vc, ens_cal, target_prior=pi_unif)
    q95_sky = fit_mondrian_conformal(p_vc_sky, vc_y, n_classes=N_CLASSES_LSST_V2, alpha=0.05)
    q95_bal = fit_mondrian_conformal(p_vc_bal, vc_y, n_classes=N_CLASSES_LSST_V2, alpha=0.05)
    md_vc = np.mean(vc_md_norm_list, axis=0)
    ens_maha_thrs = (_weighted_pct(md_vc, w_maha, 0.95), _weighted_pct(md_vc, w_maha, 0.99))
    print(
        f"  Conformal: n_inf_sky={int(np.sum(~np.isfinite(q95_sky)))}, n_inf_bal={int(np.sum(~np.isfinite(q95_bal)))} | "
        f"ens_maha_thrs={tuple(round(x, 4) for x in ens_maha_thrs)} | real_vc>thr95={(md_vc[-n_real_vc:]>ens_maha_thrs[0]).mean():.3f}",
        flush=True,
    )
    del vc_sub, vc_det, vc_all, vc_lgs_list, lp_vc, vc_md_norm_list, maha_vs_list
    gc.collect()

    def _run_ens(data_dict: Dict[str, np.ndarray], **eval_kw: Any) -> Tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
        lgs_list = []
        md_norm_list = []
        n_vis_out = None
        for m, maha in zip(members, member_mahas):
            lg, em, n_vis = _eval_split(m, data_dict, device, batch_size=64, **eval_kw)
            lgs_list.append(lg)
            md_norm_list.append(maha.score(em) / max(float(maha.threshold_95), 1e-12))
            if n_vis_out is None:
                n_vis_out = n_vis
        lp_u, jsd = mix_ensemble_uniform_log_likelihoods(lgs_list, member_cals, member_priors)
        md_ens = np.mean(md_norm_list, axis=0)
        assert n_vis_out is not None
        return lp_u, jsd, md_ens, n_vis_out

    # 8. Helper to run BASELINE zero-shot v2 bundle for exact apples-to-apples comparison on `real_test`!
    v2_bundle = json.loads((ROOT / "models/lsst_v2_onnx/lsst_v2_ens3_bundle.json").read_text())
    v2_members, v2_cals, v2_priors, v2_mahas = [], [], [], []
    for bm in v2_bundle["members"]:
        s = int(bm["seed"])
        rck = torch.load(str(v2_ckpt_dir / f"latest_resume_v2_s{s}.pt"), map_location="cpu", weights_only=False)
        m0 = BinMLv6LSST(**rck["config_fp"]["model"]).to(device)
        m0.load_state_dict(rck["best_state"])
        m0.eval()
        v2_members.append(m0)
        cd = bm["calibration"]
        v2_cals.append(TempBiasCalibration(float(cd["temperature"]), np.asarray(cd["prior_bias"]), float(cd["nll_before"]), float(cd["nll_after"]), float(cd["ece_before"]), float(cd["ece_after"]), bool(cd.get("normalize_logits", True))))
        v2_priors.append(np.asarray(bm["train_effective_prior"], dtype=np.float64))
        md0 = bm["mahalanobis"]
        v2_mahas.append(MahalanobisOODParams(np.asarray(md0["class_means"]), np.asarray(md0["precision"]), float(md0["threshold_95"]), float(md0["threshold_99"])))
    ec0 = v2_bundle["ens_calibration"]
    v2_ens_cal = TempBiasCalibration(float(ec0["temperature"]), np.asarray(ec0["prior_bias"]), float(ec0["nll_before"]), float(ec0["nll_after"]), float(ec0["ece_before"]), float(ec0["ece_after"]), bool(ec0.get("normalize_logits", False)))
    v2_sky_prior = np.asarray(v2_bundle["sky_prior"], dtype=np.float64)
    v2_thrs = (float(v2_bundle["ens_maha_thresholds"][0]), float(v2_bundle["ens_maha_thresholds"][1]))

    def _run_v2_baseline(data_dict: Dict[str, np.ndarray]) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
        lgs_l, md_l = [], []
        for m0, mh0 in zip(v2_members, v2_mahas):
            lg, em, _ = _eval_split(m0, data_dict, device, batch_size=64)
            lgs_l.append(lg)
            md_l.append(mh0.score(em) / max(float(mh0.threshold_95), 1e-12))
        lp_u, jsd = mix_ensemble_uniform_log_likelihoods(lgs_l, v2_cals, v2_priors)
        return lp_u, jsd, np.mean(md_l, axis=0)

    # 9. Evaluation A: Strictly Untouched Real Vera C. Rubin `real_test` (BEFORE v2 vs AFTER v2.1)!
    print("\n=== EVAL A: STRICTLY UNTOUCHED REAL RUBIN TEST (Future TNS + Held-out VSX/Milliquas) ===", flush=True)
    lp_rt_v2, _, md_rt_v2 = _run_v2_baseline(real_te)
    p_rt_v2_sky = apply_ensemble_prior_mode_probs(lp_rt_v2, v2_ens_cal, target_prior=v2_sky_prior)
    p_rt_v2_bal = apply_ensemble_prior_mode_probs(lp_rt_v2, v2_ens_cal, target_prior=pi_unif)

    lp_rt_v21, _, md_rt_v21, _ = _run_ens(real_te)
    p_rt_v21_sky = apply_ensemble_prior_mode_probs(lp_rt_v21, ens_cal, target_prior=RUBIN_LIVE_SKY_PRIOR)
    p_rt_v21_bal = apply_ensemble_prior_mode_probs(lp_rt_v21, ens_cal, target_prior=pi_unif)

    rt_y = real_te["label"]
    rt_y5 = np.asarray([CLASS_TO_BROAD_V2[int(c)] for c in rt_y], dtype=np.int64)
    rep_rt_v2 = classification_summary_v2(p_rt_v2_sky, rt_y, CLASS_NAMES_LSST_V2, maha_scores=md_rt_v2, maha_thrs=v2_thrs)
    rep_rt_v21 = classification_summary_v2(p_rt_v21_sky, rt_y, CLASS_NAMES_LSST_V2, conformal_q95=q95_sky, maha_scores=md_rt_v21, maha_thrs=ens_maha_thrs)
    rep_rt_v21_bal = classification_summary_v2(p_rt_v21_bal, rt_y, CLASS_NAMES_LSST_V2, conformal_q95=q95_bal, maha_scores=md_rt_v21, maha_thrs=ens_maha_thrs)
    rep_rt_v2_b5 = classification_summary_v2(merge_probs_20_to_broad5(p_rt_v2_sky), rt_y5, BROAD_NAMES_V2)
    rep_rt_v21_b5 = classification_summary_v2(merge_probs_20_to_broad5(p_rt_v21_sky), rt_y5, BROAD_NAMES_V2)

    tns_m = real_te_is_tns
    rep_tns_v2 = classification_summary_v2(p_rt_v2_sky[tns_m], rt_y[tns_m], CLASS_NAMES_LSST_V2, maha_scores=md_rt_v2[tns_m], maha_thrs=v2_thrs) if tns_m.any() else {}
    rep_tns_v21 = classification_summary_v2(p_rt_v21_sky[tns_m], rt_y[tns_m], CLASS_NAMES_LSST_V2, conformal_q95=q95_sky, maha_scores=md_rt_v21[tns_m], maha_thrs=ens_maha_thrs) if tns_m.any() else {}
    rep_tns_v2_b5 = classification_summary_v2(merge_probs_20_to_broad5(p_rt_v2_sky[tns_m]), rt_y5[tns_m], BROAD_NAMES_V2) if tns_m.any() else {}
    rep_tns_v21_b5 = classification_summary_v2(merge_probs_20_to_broad5(p_rt_v21_sky[tns_m]), rt_y5[tns_m], BROAD_NAMES_V2) if tns_m.any() else {}

    print(
        f"  ALL REAL TEST (n={rt_y.size}):\n"
        f"    v2   BEFORE: Acc={rep_rt_v2['accuracy']:.4f} F1={rep_rt_v2['macro_f1']:.4f} Broad5={rep_rt_v2_b5['accuracy']:.4f} Maha95={rep_rt_v2['maha_id_fpr95']:.4f}\n"
        f"    v2.1 AFTER : Acc={rep_rt_v21['accuracy']:.4f} F1={rep_rt_v21['macro_f1']:.4f} Broad5={rep_rt_v21_b5['accuracy']:.4f} Maha95={rep_rt_v21['maha_id_fpr95']:.4f} Conf95={rep_rt_v21['mondrian_95']}",
        flush=True,
    )
    if tns_m.any():
        print(
            f"  STRICTLY FUTURE REAL TNS TEST (n={int(tns_m.sum())}):\n"
            f"    v2   BEFORE: Acc={rep_tns_v2['accuracy']:.4f} F1={rep_tns_v2['macro_f1']:.4f} Broad5={rep_tns_v2_b5['accuracy']:.4f} Maha95={rep_tns_v2['maha_id_fpr95']:.4f}\n"
            f"    v2.1 AFTER : Acc={rep_tns_v21['accuracy']:.4f} F1={rep_tns_v21['macro_f1']:.4f} Broad5={rep_tns_v21_b5['accuracy']:.4f} Maha95={rep_tns_v21['maha_id_fpr95']:.4f} Conf95={rep_tns_v21['mondrian_95']}",
            flush=True,
        )
    del v2_members
    gc.collect()

    # 10. Evaluation B: ALL 12,537 Real Live Rubin Alerts from `lsst_broker_live.db`!
    print("\n=== EVAL B: ALL 12,537 LIVE RUBIN ALERTS (bramhaand.com real stream sanity check) ===", flush=True)
    live_all = load_live_db_all_tokenized(ft_dir / "lsst_broker_live.db")
    lp_lv, jsd_lv, md_lv, _ = _run_ens(live_all)
    p_lv_sky = apply_ensemble_prior_mode_probs(lp_lv, ens_cal, target_prior=RUBIN_LIVE_SKY_PRIOR)
    new_preds = [CLASS_NAMES_LSST_V2[int(i)] for i in np.argmax(p_lv_sky, axis=1)]
    old_cnt = collections.Counter(live_all["old_preds"])
    new_cnt = collections.Counter(new_preds)
    live_summary = {
        "n_live": len(new_preds),
        "v2_before": {
            "ood95_rate": round(float(np.mean(live_all["old_ood95"])), 4),
            "pisn_count": int(old_cnt.get("PISN", 0)),
            "slsn_count": int(old_cnt.get("SLSN-I", 0)),
            "top_classes": dict(old_cnt.most_common(12)),
        },
        "v21_after": {
            "ood95_rate": round(float(np.mean(md_lv > ens_maha_thrs[0])), 4),
            "ood99_rate": round(float(np.mean(md_lv > ens_maha_thrs[1])), 4),
            "median_maha_norm": round(float(np.median(md_lv)), 4),
            "pisn_count": int(new_cnt.get("PISN", 0)),
            "slsn_count": int(new_cnt.get("SLSN-I", 0)),
            "top_classes": dict(new_cnt.most_common(15)),
        },
    }
    print(
        f"  Live 12,537 Rubin OOD>95%: {live_summary['v2_before']['ood95_rate']:.1%} -> {live_summary['v21_after']['ood95_rate']:.1%} "
        f"(OOD>99%: {live_summary['v21_after']['ood99_rate']:.1%})\n"
        f"  PISN hallucinations: {live_summary['v2_before']['pisn_count']} -> {live_summary['v21_after']['pisn_count']} | "
        f"SLSN-I: {live_summary['v2_before']['slsn_count']} -> {live_summary['v21_after']['slsn_count']}\n"
        f"  Top predicted classes v2.1: {new_cnt.most_common(12)}",
        flush=True,
    )
    del live_all, lp_lv, p_lv_sky, md_lv
    gc.collect()

    # 11. Evaluation C: Strictly Untouched ELAsTiCC v2 `test` (154,936 Full + Year-1 3-Band + Det-Only)!
    print("\n=== EVAL C: UNTOUCHED ELAsTiCC v2 TEST (154,936 Full + Year-1 Stress + Det-Only) ===", flush=True)
    te = load_v2_split_arrays(sroot, "test")
    te_y = te["label"]
    te_y5 = np.asarray([CLASS_TO_BROAD_V2[int(c)] for c in te_y], dtype=np.int64)
    te_y19 = np.asarray([CLASS20_TO_OFFICIAL19[int(c)] for c in te_y], dtype=np.int64)
    te_y2 = np.asarray([CLASS_TO_TOP_V2[int(c)] for c in te_y], dtype=np.int64)

    lp_te, jsd_te, md_te, _ = _run_ens(te)
    p_te_el = apply_ensemble_prior_mode_probs(lp_te, ens_cal, target_prior=elasticc_sky_prior)
    p_te_bal = apply_ensemble_prior_mode_probs(lp_te, ens_cal, target_prior=pi_unif)
    rep_el_20 = classification_summary_v2(p_te_el, te_y, CLASS_NAMES_LSST_V2, maha_scores=md_te, maha_thrs=ens_maha_thrs)
    rep_el_19 = classification_summary_v2(merge_probs_20_to_official19(p_te_el), te_y19, ELASTICC2_OFFICIAL19_NAMES)
    rep_el_5 = classification_summary_v2(merge_probs_20_to_broad5(p_te_el), te_y5, BROAD_NAMES_V2)
    rep_el_2 = classification_summary_v2(merge_probs_20_to_top2(p_te_el), te_y2, TOP_NAMES_V2)
    rep_el_bal = classification_summary_v2(p_te_bal, te_y, CLASS_NAMES_LSST_V2, conformal_q95=q95_bal, maha_scores=md_te, maha_thrs=ens_maha_thrs)
    print(
        f"  ELAsTiCC v2 Full (154,936): 20-Sky Acc={rep_el_20['accuracy']:.4f} F1={rep_el_20['macro_f1']:.4f} | "
        f"19-Off={rep_el_19['accuracy']:.4f}/{rep_el_19['macro_f1']:.4f} | 5-Broad={rep_el_5['accuracy']:.4f} | "
        f"2-Top={rep_el_2['accuracy']:.5f} | BalLL={rep_el_bal['balanced_logloss']:.4f}",
        flush=True,
    )

    # Stratified 30,000 test subset for fast Year-1 stress + Detection-Only + Pure Photometry evaluation
    rng_te = np.random.default_rng(20261213)
    te_sub_idx = np.concatenate([rng_te.choice(np.where(te_y == c)[0], size=min(int((te_y == c).sum()), 2000), replace=False) for c in range(N_CLASSES_LSST_V2)])
    te_sub = _slice_dict(te, te_sub_idx)
    te_sub_y = te_sub["label"]
    te_sub_y5 = np.asarray([CLASS_TO_BROAD_V2[int(c)] for c in te_sub_y], dtype=np.int64)
    del te
    gc.collect()

    te_sub_det = _make_detonly_view(te_sub, device, seed=20261213)
    stress_results: Dict[str, Any] = {}
    for sname, d_in, kw in (
        ("year1_detonly_sparse_antares_parity", te_sub_det, {}),
        ("year1_short_0pre_7d_3band_fink", te_sub, {"horizon_days": 7.0, "pre_crop_days": 0.0, "keep_bands": (1, 2, 3), "meta_mode": "live_fink_parity"}),
        ("year1_short_0pre_14d_3band_fink", te_sub, {"horizon_days": 14.0, "pre_crop_days": 0.0, "keep_bands": (1, 2, 3), "meta_mode": "live_fink_parity"}),
        ("pure_photometry", te_sub, {"meta_mode": "pure_photometry"}),
        ("single_band_r_only", te_sub, {"keep_bands": (2,), "meta_mode": "pure_photometry"}),
    ):
        lp_s, _, md_s, nv_s = _run_ens(d_in, **kw)
        ok = nv_s >= 1
        p_s = apply_ensemble_prior_mode_probs(lp_s[ok], ens_cal, target_prior=elasticc_sky_prior)
        rs = classification_summary_v2(p_s, te_sub_y[ok], CLASS_NAMES_LSST_V2, maha_scores=md_s[ok], maha_thrs=ens_maha_thrs)
        rs5 = classification_summary_v2(merge_probs_20_to_broad5(p_s), te_sub_y5[ok], BROAD_NAMES_V2)
        stress_results[sname] = {
            "acc20": rs["accuracy"],
            "f1_20": rs["macro_f1"],
            "broad5": rs5["accuracy"],
            "maha95": rs["maha_id_fpr95"],
        }
        print(f"  Stress {sname:36s}: acc20={rs['accuracy']:.4f} f1={rs['macro_f1']:.4f} broad5={rs5['accuracy']:.4f} maha95={rs['maha_id_fpr95']:.4f}", flush=True)
    del te_sub, te_sub_det
    gc.collect()

    # 12. Evaluation D: Strictly Unseen PLAsTiCC `Mira` OOD (confirm OOD separation stays intact!)
    print("\n=== EVAL D: STRICTLY UNSEEN PLAsTiCC MIRA OOD ===", flush=True)
    mira_report: Dict[str, Any] = {}
    pl_test_dir = cache / "plasticc_test"
    if pl_test_dir.is_dir():
        pl_parts: Dict[str, List[np.ndarray]] = {k: [] for k in ("obs_feats", "times", "bands", "valid", "meta", "band_stats", "true_target", "is_lincc")}
        for pf in sorted(pl_test_dir.glob("*.npz")):
            with np.load(str(pf)) as d:
                if "true_target" not in d:
                    continue
                n_sh = int(d["true_target"].shape[0])
                for k in ("obs_feats", "times", "bands", "valid", "meta", "band_stats", "true_target"):
                    pl_parts[k].append(d[k])
                pl_parts["is_lincc"].append(d["is_lincc"].astype(bool) if "is_lincc" in d else np.ones(n_sh, dtype=bool))
        if pl_parts["true_target"]:
            pl_d = {k: np.concatenate(v, axis=0) for k, v in pl_parts.items() if v}
            m_l = pl_d["is_lincc"].astype(bool)
            pl_d = {k: v[m_l] for k, v in pl_d.items()}
            tt = pl_d["true_target"].astype(np.int64)
            is_mira = tt == 53
            mapped = np.array([PLASTICC_TO_V2_IDX.get(int(t)) is not None for t in tt], dtype=bool)
            # Evaluate all Miras + 15,000 mapped PLAsTiCC objects
            rng_pl = np.random.default_rng(42)
            map_idx = np.where(mapped)[0]
            sub_map = rng_pl.choice(map_idx, size=min(15000, map_idx.size), replace=False)
            sel_pl = np.concatenate([sub_map, np.where(is_mira)[0]])
            pl_sub = {k: v[sel_pl] for k, v in pl_d.items() if k in ("obs_feats", "times", "bands", "valid", "meta", "band_stats")}
            pl_sub["meta"] = map_plasticc_v1_meta8_to_v2_meta15(pl_sub["meta"])
            pl_sub["label"] = np.zeros(sel_pl.size, dtype=np.int64)
            lp_pl, _, md_pl, _ = _run_ens(pl_sub)
            id_m = md_pl[: sub_map.size]
            ood_m = md_pl[sub_map.size :]
            roc_m, pr_m = binary_roc_pr_auc(
                np.concatenate([id_m, ood_m]),
                np.concatenate([np.zeros(id_m.size, dtype=np.int64), np.ones(ood_m.size, dtype=np.int64)]),
            )
            p_pl = apply_ensemble_prior_mode_probs(lp_pl[: sub_map.size], ens_cal, target_prior=elasticc_sky_prior)
            y_pl = np.array([PLASTICC_TO_V2_IDX[int(t)] for t in tt[sub_map]], dtype=np.int64)
            mira_report = {
                "n_mira": int(ood_m.size),
                "mira_maha_roc_auc": round(float(roc_m), 4),
                "mira_maha_pr_auc": round(float(pr_m), 4),
                "mira_maha_gt95_rate": round(float(np.mean(ood_m > ens_maha_thrs[0])), 4),
                "plasticc_mapped_acc": round(float(np.mean(np.argmax(p_pl, axis=1) == y_pl)), 4),
            }
            print("  PLAsTiCC + Unseen Mira:", mira_report, flush=True)
            del pl_d, pl_sub
            gc.collect()

    # 13. Evaluation E: All 15 Interactive LSST Simulator Presets (default seed=42, disjoint from training seeds >=100000!)
    print("\n=== EVAL E: ALL 15 INTERACTIVE LSST SIMULATOR PRESETS (seed=42) ===", flush=True)
    sim_checks: Dict[str, Any] = {}
    for pkey, spec in LSST_SIM_PRESETS.items():
        sim = simulate_lsst_event(pkey, seed=42)
        m = sim["meta"]
        is_gal = bool(m.get("is_galactic"))
        hr, hgr = m.get("hostgal_mag_r"), m.get("hostgal_gr")
        mv = encode_lsst_metadata_v2(
            hostgal_photoz=None if is_gal else m.get("hostgal_photoz"),
            hostgal_photoz_err=None if is_gal else m.get("hostgal_photoz_err"),
            mwebv=m.get("mwebv"),
            ra_deg=m.get("ra"),
            dec_deg=m.get("dec"),
            hostgal_nmatch=0 if is_gal else 1,
            hostgal_snsep=None if is_gal else m.get("hostgal_snsep"),
            hostgal_mag_r=None if is_gal else hr,
            hostgal_mag_g=None if (is_gal or hr is None or hgr is None) else (float(hr) + float(hgr)),
        )
        tok = tokenize_lsst_v2_lightcurve(sim["mjd"], sim["bands"], sim["flux"], sim["flux_err"], sim["detected"], meta_vec=mv, max_len=MAX_SEQ_LEN_LSST)
        d1 = {
            "obs_feats": tok["obs_feats"][None, ...],
            "times": tok["times"][None, ...],
            "bands": tok["bands"][None, ...],
            "valid": tok["valid"][None, ...],
            "meta": tok["meta"][None, ...],
            "band_stats": tok["band_stats"][None, ...],
            "label": np.zeros((1,), dtype=np.int64),
        }
        lp1, _, md1, _ = _run_ens(d1)
        ps1 = apply_ensemble_prior_mode_probs(lp1, ens_cal, target_prior=RUBIN_LIVE_SKY_PRIOR)[0]
        pb1 = apply_ensemble_prior_mode_probs(lp1, ens_cal, target_prior=pi_unif)[0]
        det1 = tok.get("detectability") or {}
        if det1.get("is_flat"):
            top_s, top_b = "Flat", "Flat"
            p_s_val, p_b_val = float(det1.get("p_flat", 0.95)), float(det1.get("p_flat", 0.95))
        else:
            top_s = CLASS_NAMES_LSST_V2[int(np.argmax(ps1))]
            top_b = CLASS_NAMES_LSST_V2[int(np.argmax(pb1))]
            p_s_val, p_b_val = float(np.max(ps1)), float(np.max(pb1))
        sim_checks[pkey] = {
            "expected": spec["expected_class"],
            "pred_sky": top_s,
            "p_sky": round(p_s_val, 3),
            "pred_bal": top_b,
            "p_bal": round(p_b_val, 3),
            "maha": round(float(md1[0]), 3),
        }
        print(f"  {pkey:14s}: exp={spec['expected_class']:12s} | sky={top_s:12s} ({p_s_val:.3f}) | bal={top_b:12s} ({p_b_val:.3f}) | maha={md1[0]:.2f}", flush=True)

    # 14. Write Production-Ready `lsst_v2_ens3_bundle.json` into `models/lsst_v21_onnx/`!
    onnx_members_meta = []
    for info, cal_s, p_eff, maha_s in zip(onnx_infos, member_cals, member_priors, member_mahas):
        onnx_members_meta.append({
            "seed": int(info["seed"]),
            "onnx_file": info["ox_name"],
            "size_mb": info["size_mb"],
            "max_logit_diff": info["max_logit_diff"],
            "max_embed_diff": info["max_embed_diff"],
            "calibration": cal_s.to_dict(),
            "train_effective_prior": p_eff.tolist(),
            "mahalanobis": {
                "class_means": maha_s.class_means.tolist(),
                "precision": maha_s.precision.tolist(),
                "threshold_95": float(maha_s.threshold_95),
                "threshold_99": float(maha_s.threshold_99),
            },
        })

    bundle = {
        "bundle_version": "binml-lsst-v2.1-rubin-finetuned-onnx",
        "taxonomy": "elasticc2-20class",
        "meta_dim": META_DIM_LSST_V2,
        "class_names": list(CLASS_NAMES_LSST_V2),
        "n_members": len(onnx_members_meta),
        "members": onnx_members_meta,
        "ens_calibration": ens_cal.to_dict(),
        "balanced_prior": pi_unif.tolist(),
        "sky_prior": RUBIN_LIVE_SKY_PRIOR.tolist(),
        "elasticc_sky_prior": elasticc_sky_prior.tolist(),
        "ens_maha_thresholds": list(ens_maha_thrs),
        "conformal_q95_balanced": q95_bal.tolist(),
        "conformal_q95_sky": q95_sky.tolist(),
        "benchmark_summary": {
            "elasticc2_20class_sky_acc": rep_el_20["accuracy"],
            "elasticc2_20class_sky_macro_f1": rep_el_20["macro_f1"],
            "elasticc2_19class_sky_acc": rep_el_19["accuracy"],
            "elasticc2_19class_sky_macro_f1": rep_el_19["macro_f1"],
            "elasticc2_5broad_acc": rep_el_5["accuracy"],
            "elasticc2_2top_acc": rep_el_2["accuracy"],
            "elasticc2_20class_bal_macro_f1": rep_el_bal["macro_f1"],
            "elasticc2_20class_bal_logloss": rep_el_bal["balanced_logloss"],
            "real_rubin_test_acc": rep_rt_v21["accuracy"],
            "real_rubin_test_macro_f1": rep_rt_v21["macro_f1"],
            "real_rubin_future_tns_acc": rep_tns_v21.get("accuracy"),
            "real_rubin_live_ood95_rate": live_summary["v21_after"]["ood95_rate"],
            "sky_ece": rep_el_20["ece"],
        },
    }
    bundle_path = export_dir / "lsst_v2_ens3_bundle.json"
    bundle_path.write_text(json.dumps(bundle, indent=2))
    print(f"\n[ONNX v2.1] Wrote verified bundle -> {bundle_path}", flush=True)

    report = {
        "version": "binml-lsst-v2.1-rubin-finetuned",
        "elapsed_min": round((time.time() - t_all) / 60.0, 2),
        "seeds": list(seeds),
        "seed_histories": {f"s{ck['seed']}": {"best_epoch": ck["best_epoch"], "best_score": ck["best_score"], "history": ck["history"]} for ck in v21_ckpts},
        "onnx_parity": [{"seed": i["seed"], "size_mb": i["size_mb"], "max_logit_diff": i["max_logit_diff"], "max_embed_diff": i["max_embed_diff"]} for i in onnx_infos],
        "real_rubin_test_before_v2": rep_rt_v2,
        "real_rubin_test_after_v21": rep_rt_v21,
        "real_rubin_test_after_v21_balanced": rep_rt_v21_bal,
        "real_rubin_test_broad5_before_v2": rep_rt_v2_b5,
        "real_rubin_test_broad5_after_v21": rep_rt_v21_b5,
        "real_rubin_future_tns_before_v2": rep_tns_v2,
        "real_rubin_future_tns_after_v21": rep_tns_v21,
        "real_rubin_future_tns_broad5_before_v2": rep_tns_v2_b5,
        "real_rubin_future_tns_broad5_after_v21": rep_tns_v21_b5,
        "live_12537_rubin_comparison": live_summary,
        "elasticc2_test_20class_sky": rep_el_20,
        "elasticc2_test_19class_sky": rep_el_19,
        "elasticc2_test_broad5_sky": rep_el_5,
        "elasticc2_test_top2_sky": rep_el_2,
        "elasticc2_test_20class_balanced": rep_el_bal,
        "elasticc2_stress_tests": stress_results,
        "plasticc_and_unseen_mira_ood": mira_report,
        "simulator_15_presets": sim_checks,
        "ens_maha_thresholds": list(ens_maha_thrs),
    }
    eval_path = results_dir / "lsst_v21_eval.json"
    eval_path.write_text(json.dumps(report, indent=2))
    print(f"=== BinML-LSST v2.1 COMPLETE in {report['elapsed_min']}m -> {eval_path} ===", flush=True)


if __name__ == "__main__":
    main()
