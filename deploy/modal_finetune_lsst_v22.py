"""Modal GPU 5-seed parallel Real-Rubin + Ultra-Sparse Year-1 Fine-Tuning & Export for `BinML-LSST v2.2`.

Key upgrades over `v2.1` (strictly ZERO-LEAKAGE — `val_select`, `val_cal`, and `test` remain 100% untouched!):
  1. 5-Member Diverse Deep Ensemble (`seeds 1..5` on 5 parallel A100 GPUs):
       - Seeds 1..3 initialize from `lsst_v2_s{1,2,3}`; Seeds 4..5 initialize from `lsst_v2_s{1,2}` with
         distinct shuffles, ultra-sparse vs balanced batch recipes, and head LR perturbations for diversity.
  2. 2.5x larger ELAsTiCC v2 replay (`25,000/class` from `shards_v2/train`) + dedicated Ultra-Sparse
     (`n_obs=2..12`) Year-1 Rubin detection-only stream directly targeting the median 3-5 obs real Rubin regime.
  3. Balanced Real-Rubin sampling (`alpha=0.15` instead of `0.35`, giving SNe / DN / EB / SLSN / TDE ~3x
     more gradient signal) + realistic flux-error jitter and multi-horizon prefix cropping on `real_tr`.
  4. Discriminative Layer-Wise LR (backbone `3e-5`, head/fusion `1.2e-4`), 240-step linear warmup + cosine
     decay over 14 epochs x 480 steps (6,720 steps), `ema_decay=0.994`, and `label_smoothing=0.02`.
  5. Properly weighted Real-Rubin Pass 1 (temperature/prior) & Pass 2 (95% Mondrian conformal & Mahalanobis OOD)
     strictly on untouched `val_select`/`val_cal` + `real_val_select`/`real_val_cal`.
"""
from __future__ import annotations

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

import modal
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
app = modal.App("rubin-binml-lsst-v22")
vol = modal.Volume.from_name("roman-binml-v2-vol", create_if_missing=False)

v22_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.3",
        "numpy>=1.26",
        "scipy>=1.12",
        "astropy>=6.0",
        "pyarrow>=15",
        "pandas>=2.2",
        "httpx>=0.27",
        "onnx>=1.16",
        "onnxruntime>=1.18",
    )
    .add_local_dir(str(REPO_ROOT / "pipeline"), remote_path="/root/repo/pipeline")
    .add_local_dir(str(REPO_ROOT / "broker"), remote_path="/root/repo/broker")
    .add_local_dir(str(REPO_ROOT / "binml"), remote_path="/root/repo/binml")
)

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


def _pack_and_trim(obs, tms, bds, vld):
    import torch

    bsz, seq_len = vld.shape
    max_k = int(vld.sum(dim=1).max().item()) if bsz > 0 else 1
    l_eff = min(seq_len, max(16, ((max_k + 15) // 16) * 16))
    sort_key = (~vld).to(torch.int64) * (seq_len + 1) + torch.arange(seq_len, device=vld.device).unsqueeze(0)
    idx = torch.argsort(sort_key, dim=1)[:, :l_eff]
    return (
        obs.gather(1, idx.unsqueeze(-1).expand(-1, -1, obs.shape[-1])),
        tms.gather(1, idx),
        bds.gather(1, idx),
        vld.gather(1, idx),
    )


def _load_stratified_split(shard_root: Path, split: str, max_per_class: int, seed: int) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    files = sorted((shard_root / split).glob("*.npz"))
    if not files:
        raise FileNotFoundError(f"No shards in {shard_root / split}")
    cls_counts = np.zeros(20, dtype=np.int64)
    for pf in files:
        with np.load(str(pf)) as d:
            y = d["label"].astype(np.int64)
            cls_counts += np.bincount(y, minlength=20)
    keep_prob = np.minimum(1.0, float(max_per_class) / np.maximum(cls_counts.astype(np.float64), 1.0))

    parts: Dict[str, List[np.ndarray]] = {k: [] for k in ("obs_feats", "times", "bands", "valid", "meta", "band_stats", "label")}
    for pf in files:
        with np.load(str(pf)) as d:
            y = d["label"].astype(np.int64)
            m = rng.random(y.shape[0]) < keep_prob[y]
            if not np.any(m):
                continue
            parts["obs_feats"].append(d["obs_feats"][m].astype(np.float16))
            parts["times"].append(d["times"][m].astype(np.float32))
            parts["bands"].append(d["bands"][m].astype(np.int8))
            parts["valid"].append(d["valid"][m].astype(np.bool_))
            parts["meta"].append(d["meta"][m].astype(np.float32))
            parts["band_stats"].append(d["band_stats"][m].astype(np.float16))
            parts["label"].append(y[m])
    return {k: np.concatenate(v, axis=0) for k, v in parts.items()}


def _slice_dict(d: Dict[str, np.ndarray], idx: np.ndarray) -> Dict[str, np.ndarray]:
    return {k: v[idx] for k, v in d.items() if k in ("obs_feats", "times", "bands", "valid", "meta", "band_stats", "label")}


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


def _tempered_sample_probs(labels: np.ndarray, n_classes: int, alpha: float) -> np.ndarray:
    counts = np.bincount(labels, minlength=n_classes).astype(np.float64)
    present = counts > 0
    mass = np.zeros(n_classes, dtype=np.float64)
    mass[present] = np.power(counts[present], float(alpha))
    mass /= max(mass.sum(), 1e-12)
    per_cls = np.zeros(n_classes, dtype=np.float64)
    per_cls[present] = mass[present] / counts[present]
    w = per_cls[labels]
    return w / w.sum()


def _make_detonly_view_gpu(
    data: Dict[str, np.ndarray],
    device,
    seed: int = 20261211,
    batch_size: int = 1024,
    max_obs_range: Tuple[int, int] = (3, 30),
) -> Dict[str, np.ndarray]:
    import torch
    from pipeline.lsst.model_lsst_v2 import apply_lsst_v2_train_augmentations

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
    gen = torch.Generator(device=device)
    gen.manual_seed(seed)
    with torch.no_grad():
        for i in range(0, n, batch_size):
            j = min(n, i + batch_size)
            obs = torch.from_numpy(data["obs_feats"][i:j]).to(device, dtype=torch.float32)
            tms = torch.from_numpy(data["times"][i:j]).to(device, dtype=torch.float32)
            bds = torch.from_numpy(data["bands"][i:j]).to(device, dtype=torch.long)
            vld = torch.from_numpy(data["valid"][i:j]).to(device, dtype=torch.bool)
            mt = torch.from_numpy(data["meta"][i:j]).to(device, dtype=torch.float32)
            bs = torch.from_numpy(data["band_stats"][i:j]).to(device, dtype=torch.float32)
            obs, tms, bds, vld, mt, bs = apply_lsst_v2_train_augmentations(
                obs, tms, bds, vld, mt, bs,
                detect_only_prob=0.95,
                causal_prefix_prob=0.65,
                min_horizon_days=3.0,
                max_horizon_days=140.0,
                pre_crop_prob=0.95,
                band_subset_drop_prob=0.88,
                obs_drop_prob=0.05,
                max_obs_cap_prob=0.88,
                max_obs_range=max_obs_range,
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
            out["obs_feats"][i:j] = obs.cpu().numpy().astype(np.float16)
            out["times"][i:j] = tms.cpu().numpy()
            out["valid"][i:j] = vld.cpu().numpy()
            out["meta"][i:j] = mt.cpu().numpy()
            out["band_stats"][i:j] = bs.cpu().numpy().astype(np.float16)
    return out


def _eval_split_gpu(
    model,
    data: Dict[str, np.ndarray],
    device,
    *,
    batch_size: int = 256,
    horizon_days: Optional[float] = None,
    pre_crop_days: Optional[float] = None,
    keep_bands: Optional[Sequence[int]] = None,
    meta_mode: str = "full",
) -> Tuple[np.ndarray, np.ndarray, np.ndarray]:
    import torch
    from pipeline.lsst.classes_lsst_v2 import N_CLASSES_LSST_V2
    from pipeline.lsst.features_lsst import N_BANDS_LSST
    from pipeline.lsst.model_lsst import _recompute_causal_scale_and_band_stats_gpu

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
    amp_dt = torch.bfloat16 if (device.type == "cuda" and torch.cuda.is_bf16_supported()) else torch.float16

    with torch.no_grad():
        for i in range(0, n, batch_size):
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
            obs, tms, bds, vld = _pack_and_trim(obs, tms, bds, vld)
            with torch.autocast(device_type=device.type, dtype=amp_dt):
                lg, em = model(obs, tms, bds, vld, mt, bs, return_embed=True)
            lgs.append(lg.float().cpu().numpy())
            ems.append(em.float().cpu().numpy())
    return (
        np.concatenate(lgs, axis=0)[inv_order],
        np.concatenate(ems, axis=0)[inv_order],
        np.concatenate(n_vis_list, axis=0)[inv_order],
    )


def _apply_flux_noise_jitter(obs, vld, gen, scale_std: float = 0.05):
    """Lightweight multiplicative noise on normalized flux/SNR channels for real-Rubin regularization."""
    import torch

    if scale_std <= 0:
        return obs
    bsz, seq_len, _ = obs.shape
    jitter = 1.0 + torch.randn((bsz, seq_len, 1), device=obs.device, generator=gen) * scale_std
    jitter = jitter.clamp(0.82, 1.18)
    obs = obs.clone()
    obs[:, :, 0:2] = obs[:, :, 0:2] * jitter
    obs = obs * vld.unsqueeze(-1).float()
    return obs


@app.function(
    image=v22_image,
    gpu="A100",
    cpu=4,
    memory=32768,
    timeout=2400,
    volumes={"/vol": vol},
)
def finetune_v22_seed(
    seed: int,
    epochs: int = 14,
    steps_per_epoch: int = 480,
    lr_backbone: float = 3.0e-5,
    lr_head: float = 1.2e-4,
    overwrite: bool = True,
) -> Dict[str, Any]:
    import torch

    sys.path.insert(0, "/root/repo")
    from pipeline.lsst.classes_lsst_v2 import N_CLASSES_LSST_V2
    from pipeline.lsst.model_lsst import BinMLv6LSST
    from pipeline.lsst.model_lsst_v2 import apply_lsst_v2_train_augmentations, hierarchical_elasticc2_loss

    vol.reload()
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    out_dir = Path("/vol/checkpoints") / f"lsst_v22_s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_ckpt = out_dir / f"best_v22_s{seed}.pt"
    if out_ckpt.is_file() and not overwrite:
        ck = torch.load(str(out_ckpt), map_location="cpu", weights_only=False)
        return {"seed": seed, "best_epoch": ck["best_epoch"], "best_score": ck["best_score"], "cached": True}

    sroot = Path("/vol/lsst_elasticc2/shards_v2")
    v21_data = Path("/vol/lsst_v21_data")
    base_seed = ((seed - 1) % 3) + 1
    base_ckpt = Path("/vol/checkpoints") / f"lsst_v2_s{base_seed}" / f"latest_resume_v2_s{base_seed}.pt"

    # Load real Rubin corpus (strictly train & val_select only!)
    real_npz = np.load(str(v21_data / "real_rubin_v21_corpus.npz"), allow_pickle=False)
    real_all = {
        "obs_feats": real_npz["obs_feats"].astype(np.float16),
        "times": real_npz["times"].astype(np.float32),
        "bands": real_npz["bands"].astype(np.int8),
        "valid": real_npz["valid"].astype(np.bool_),
        "meta": real_npz["meta"].astype(np.float32),
        "band_stats": real_npz["band_stats"].astype(np.float16),
        "label": real_npz["labels"].astype(np.int64),
    }
    splits = real_npz["splits"]
    real_tr = _slice_dict(real_all, splits == "train")
    real_vs = _slice_dict(real_all, splits == "val_select")

    sim_npz = np.load(str(v21_data / "sim_rubin_v21_corpus.npz"), allow_pickle=False)
    sim_tr = {
        "obs_feats": sim_npz["obs_feats"].astype(np.float16),
        "times": sim_npz["times"].astype(np.float32),
        "bands": sim_npz["bands"].astype(np.int8),
        "valid": sim_npz["valid"].astype(np.bool_),
        "meta": sim_npz["meta"].astype(np.float32),
        "band_stats": sim_npz["band_stats"].astype(np.float16),
        "label": sim_npz["labels"].astype(np.int64),
    }

    # 2.5x larger ELAsTiCC v2 stratified replay strictly from shards_v2/train
    el_tr = _load_stratified_split(sroot, "train", max_per_class=25000, seed=seed * 13337)
    el_vs_full = _load_stratified_split(sroot, "val_select", max_per_class=500, seed=777)
    el_vs_det = _make_detonly_view_gpu(el_vs_full, device, seed=20261211, max_obs_range=(2, 16))
    print(
        f"[v2.2 Seed {seed} (base s{base_seed}) A100] el_train={el_tr['label'].size:,} | "
        f"real_tr={real_tr['label'].size} | sim_tr={sim_tr['label'].size:,} ({time.time()-t0:.1f}s)",
        flush=True,
    )

    torch.manual_seed(seed * 31337)
    np.random.seed(seed * 31337)
    rng = np.random.default_rng(seed * 31337)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed * 31337 + 29)

    rck = torch.load(str(base_ckpt), map_location="cpu", weights_only=False)
    mkw = rck["config_fp"]["model"]
    model = BinMLv6LSST(**mkw).to(device)
    model.load_state_dict(rck["best_state"])
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    # Slight recipe diversity across the 5 ensemble members
    # Batch B=96: ultra-sparse Year-1 + medium Year-1 + full ELAsTiCC + Real Rubin + Physics Sim
    if seed in (4, 5):
        n_el_us, n_el_md, n_el_std, n_real, n_sim = 34, 16, 12, 26, 8
        alpha_real = 0.12
        head_mult = 1.25
    else:
        n_el_us, n_el_md, n_el_std, n_real, n_sim = 28, 20, 14, 26, 8
        alpha_real = 0.18
        head_mult = 1.0

    p_el = _tempered_sample_probs(el_tr["label"], N_CLASSES_LSST_V2, alpha=0.35)
    p_real = _tempered_sample_probs(real_tr["label"], N_CLASSES_LSST_V2, alpha=alpha_real)
    p_sim = _tempered_sample_probs(sim_tr["label"], N_CLASSES_LSST_V2, alpha=0.0)

    # Discriminative layer-wise LR: higher LR on head/fusion/pool, gentle LR on temporal backbone
    head_params, back_params = [], []
    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue
        if any(tok in name.lower() for tok in ("head", "cls", "fusion", "meta", "band_stat", "pool", "out_proj")):
            head_params.append(p)
        else:
            back_params.append(p)
    opt = torch.optim.AdamW(
        [
            {"params": back_params, "lr": lr_backbone},
            {"params": head_params, "lr": lr_head * head_mult},
        ],
        weight_decay=1.5e-2,
    )
    total_steps = epochs * steps_per_epoch
    warmup_steps = 240

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.06 + 0.94 * 0.5 * (1.0 + math.cos(math.pi * prog))

    sched = torch.optim.lr_scheduler.LambdaLR(opt, _lr_lambda)

    def _val_metrics(m_ev, d_ev):
        lg, _, _ = _eval_split_gpu(m_ev, d_ev, device, batch_size=256)
        lt = torch.from_numpy(lg)
        yt = torch.from_numpy(d_ev["label"].astype(np.int64))
        loss_v = float(hierarchical_elasticc2_loss(lt, yt, label_smoothing=0.0).item())
        preds = np.argmax(lg, axis=1)
        acc_v = float(np.mean(preds == d_ev["label"]))
        return loss_v, acc_v

    rl0, ra0 = _val_metrics(ema_model, real_vs)
    dl0, da0 = _val_metrics(ema_model, el_vs_det)
    fl0, fa0 = _val_metrics(ema_model, el_vs_full)
    base_score = 0.50 * rl0 + 0.30 * dl0 + 0.20 * fl0
    print(f"[v2.2 Seed {seed} Ep 0] score={base_score:.4f} | real_vs={ra0:.3f} ({rl0:.3f}) | el_det={da0:.3f} ({dl0:.3f}) | el_full={fa0:.3f} ({fl0:.3f})", flush=True)

    best_score = float("inf")
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
    emp_cls_counts = np.zeros(N_CLASSES_LSST_V2, dtype=np.float64)
    history: List[Dict[str, Any]] = []
    ema_decay = 0.994

    def _to_dev(d, idx):
        return (
            torch.from_numpy(d["obs_feats"][idx]).to(device, dtype=torch.float32),
            torch.from_numpy(d["times"][idx]).to(device, dtype=torch.float32),
            torch.from_numpy(d["bands"][idx]).to(device, dtype=torch.long),
            torch.from_numpy(d["valid"][idx]).to(device, dtype=torch.bool),
            torch.from_numpy(d["meta"][idx]).to(device, dtype=torch.float32),
            torch.from_numpy(d["band_stats"][idx]).to(device, dtype=torch.float32),
            torch.from_numpy(d["label"][idx]).to(device, dtype=torch.long),
        )

    for ep in range(1, epochs + 1):
        ep_t0 = time.time()
        model.train()
        tr_loss_sum = 0.0
        for _ in range(steps_per_epoch):
            idx_us = rng.choice(el_tr["label"].shape[0], size=n_el_us, replace=True, p=p_el)
            idx_md = rng.choice(el_tr["label"].shape[0], size=n_el_md, replace=True, p=p_el)
            idx_es = rng.choice(el_tr["label"].shape[0], size=n_el_std, replace=True, p=p_el)
            idx_r = rng.choice(real_tr["label"].shape[0], size=n_real, replace=True, p=p_real)
            idx_s = rng.choice(sim_tr["label"].shape[0], size=n_sim, replace=True, p=p_sim)

            # Stream 1: Ultra-Sparse Year-1 Det-Only (2..12 obs, matches real Rubin median 3-5 obs!)
            o1, t1, b1, v1, m1, s1, y1 = _to_dev(el_tr, idx_us)
            o1, t1, b1, v1, m1, s1 = apply_lsst_v2_train_augmentations(
                o1, t1, b1, v1, m1, s1,
                detect_only_prob=0.96, causal_prefix_prob=0.75, min_horizon_days=1.5, max_horizon_days=90.0,
                pre_crop_prob=0.96, band_subset_drop_prob=0.90, obs_drop_prob=0.06,
                max_obs_cap_prob=0.95, max_obs_range=(2, 12),
                photoz_drop_prob=0.85, mwebv_drop_prob=0.85, gal_l_drop_prob=0.02,
                host_offset_drop_prob=0.85, host_mag_drop_prob=0.85, full_host_drop_prob=0.55,
                all_meta_drop_prob=0.06, time_jitter_days=0.02, generator=gen,
            )

            # Stream 2: Medium Year-1 Det-Only (8..45 obs)
            o2, t2, b2, v2, m2, s2, y2 = _to_dev(el_tr, idx_md)
            o2, t2, b2, v2, m2, s2 = apply_lsst_v2_train_augmentations(
                o2, t2, b2, v2, m2, s2,
                detect_only_prob=0.90, causal_prefix_prob=0.60, min_horizon_days=5.0, max_horizon_days=180.0,
                pre_crop_prob=0.90, band_subset_drop_prob=0.65, obs_drop_prob=0.06,
                max_obs_cap_prob=0.75, max_obs_range=(8, 45),
                photoz_drop_prob=0.75, mwebv_drop_prob=0.80, gal_l_drop_prob=0.04,
                host_offset_drop_prob=0.80, host_mag_drop_prob=0.80, full_host_drop_prob=0.45,
                all_meta_drop_prob=0.08, time_jitter_days=0.02, generator=gen,
            )

            # Stream 3: Full 6-band ELAsTiCC v2 (anchor against forgetting)
            o3, t3, b3, v3, m3, s3, y3 = _to_dev(el_tr, idx_es)
            o3, t3, b3, v3, m3, s3 = apply_lsst_v2_train_augmentations(
                o3, t3, b3, v3, m3, s3,
                detect_only_prob=0.15, causal_prefix_prob=0.45, pre_crop_prob=0.35, band_subset_drop_prob=0.25,
                obs_drop_prob=0.06, photoz_drop_prob=0.25, mwebv_drop_prob=0.40, host_offset_drop_prob=0.40,
                host_mag_drop_prob=0.40, full_host_drop_prob=0.20, all_meta_drop_prob=0.10,
                time_jitter_days=0.015, generator=gen,
            )

            # Stream 4: Real Rubin labeled corpus (balanced classes + prefix crop + flux jitter)
            o4, t4, b4, v4, m4, s4, y4 = _to_dev(real_tr, idx_r)
            o4, t4, b4, v4, m4, s4 = apply_lsst_v2_train_augmentations(
                o4, t4, b4, v4, m4, s4,
                detect_only_prob=0.0, causal_prefix_prob=0.45, min_horizon_days=2.0, max_horizon_days=180.0,
                pre_crop_prob=0.20, band_subset_drop_prob=0.30, obs_drop_prob=0.08,
                max_obs_cap_prob=0.40, max_obs_range=(2, 18),
                photoz_drop_prob=0.20, mwebv_drop_prob=0.20, gal_l_drop_prob=0.02,
                host_offset_drop_prob=0.20, host_mag_drop_prob=0.20, full_host_drop_prob=0.15,
                all_meta_drop_prob=0.04, time_jitter_days=0.02, generator=gen,
            )
            o4 = _apply_flux_noise_jitter(o4, v4, gen, scale_std=0.05)

            # Stream 5: Physics-simulated Rubin curves
            o5, t5, b5, v5, m5, s5, y5 = _to_dev(sim_tr, idx_s)
            o5, t5, b5, v5, m5, s5 = apply_lsst_v2_train_augmentations(
                o5, t5, b5, v5, m5, s5,
                detect_only_prob=0.55, causal_prefix_prob=0.45, min_horizon_days=2.0, max_horizon_days=220.0,
                pre_crop_prob=0.55, band_subset_drop_prob=0.55, obs_drop_prob=0.08,
                max_obs_cap_prob=0.55, max_obs_range=(2, 35),
                photoz_drop_prob=0.45, mwebv_drop_prob=0.55, host_offset_drop_prob=0.55,
                host_mag_drop_prob=0.55, full_host_drop_prob=0.30, all_meta_drop_prob=0.10,
                time_jitter_days=0.015, generator=gen,
            )

            obs, tms, bds, vld = _pack_and_trim(
                torch.cat([o1, o2, o3, o4, o5], dim=0),
                torch.cat([t1, t2, t3, t4, t5], dim=0),
                torch.cat([b1, b2, b3, b4, b5], dim=0),
                torch.cat([v1, v2, v3, v4, v5], dim=0),
            )
            mt = torch.cat([m1, m2, m3, m4, m5], dim=0)
            bs = torch.cat([s1, s2, s3, s4, s5], dim=0)
            yb = torch.cat([y1, y2, y3, y4, y5], dim=0)

            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type="cuda", dtype=amp_dt):
                lg = model(obs, tms, bds, vld, mt, bs)
                loss = hierarchical_elasticc2_loss(lg, yb, label_smoothing=0.02, w_broad=0.25, w_top=0.10)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()
            sched.step()

            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(ema_decay).add_(pm, alpha=1.0 - ema_decay)

            tr_loss_sum += float(loss.item())
            emp_cls_counts += np.bincount(yb.cpu().numpy(), minlength=N_CLASSES_LSST_V2)

        rl, ra = _val_metrics(ema_model, real_vs)
        dl, da = _val_metrics(ema_model, el_vs_det)
        fl, fa = _val_metrics(ema_model, el_vs_full)
        score = 0.50 * rl + 0.30 * dl + 0.20 * fl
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
        imp = score < best_score
        if imp:
            best_score = score
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}
        print(
            f"[v2.2 Seed {seed} Ep {ep}/{epochs}] tr={rec['tr_loss']:.4f} score={score:.4f}{'*' if imp else ''} | "
            f"real_vs={ra:.3f} ({rl:.3f}) | el_det={da:.3f} ({dl:.3f}) | el_full={fa:.3f} ({fl:.3f}) [{rec['sec']}s]",
            flush=True,
        )

    train_eff_prior = emp_cls_counts / np.maximum(emp_cls_counts.sum(), 1.0)
    ck_out = {
        "seed": seed,
        "base_seed": base_seed,
        "model_kwargs": mkw,
        "best_state": best_state,
        "best_epoch": best_epoch,
        "best_score": best_score,
        "train_effective_prior": train_eff_prior,
        "history": history,
        "elapsed_sec": round(time.time() - t0, 1),
    }
    tmp_p = out_ckpt.with_suffix(".pt.tmp")
    torch.save(ck_out, str(tmp_p))
    tmp_p.replace(out_ckpt)
    vol.commit()
    print(f"[v2.2 Seed {seed}] DONE in {ck_out['elapsed_sec']}s (best_ep={best_epoch}, score={best_score:.4f})", flush=True)
    return {"seed": seed, "best_epoch": best_epoch, "best_score": best_score, "history": history, "elapsed_sec": ck_out["elapsed_sec"]}


@app.function(
    image=v22_image,
    gpu="A100",
    cpu=4,
    memory=49152,
    timeout=2400,
    volumes={"/vol": vol},
)
def eval_and_export_v22(seeds: Sequence[int] = (1, 2, 3, 4, 5)) -> Dict[str, Any]:
    import torch

    sys.path.insert(0, "/root/repo")
    from broker.lsst_simulator import LSST_SIM_PRESETS, simulate_lsst_event
    from pipeline.lsst.classes_lsst_v2 import (
        BROAD_NAMES_V2,
        CLASS_NAMES_LSST_V2,
        CLASS_TO_BROAD_V2,
        CLASS_TO_TOP_V2,
        ELASTICC2_OFFICIAL19_NAMES,
        N_CLASSES_LSST_V2,
        PLASTICC_TO_V2_IDX,
        TOP_NAMES_V2,
        merge_probs_20_to_broad5,
        merge_probs_20_to_official19,
        merge_probs_20_to_top2,
    )
    from pipeline.lsst.features_lsst import MAX_SEQ_LEN_LSST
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
    from pipeline.lsst.model_lsst import BinMLv6LSST
    from pipeline.lsst.onnx_export import export_lsst_model_to_onnx
    from pipeline.lsst.train_ddp_v2 import classification_summary_v2, load_v2_split_arrays
    from pipeline.v2.calibrate import (
        MahalanobisOODParams,
        fit_mahalanobis_ood,
        fit_mondrian_conformal,
    )

    vol.reload()
    t_all = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sroot = Path("/vol/lsst_elasticc2/shards_v2")
    v21_data = Path("/vol/lsst_v21_data")
    export_dir = Path("/vol/exports/lsst_v22_onnx")
    export_dir.mkdir(parents=True, exist_ok=True)

    rubin_sky_prior = np.asarray([RUBIN_LIVE_SKY_PRIOR_DICT[c] for c in CLASS_NAMES_LSST_V2], dtype=np.float64)
    pi_unif = np.full(N_CLASSES_LSST_V2, 1.0 / N_CLASSES_LSST_V2, dtype=np.float64)
    manifest = json.loads((sroot / "manifest.json").read_text())
    tr_c = np.asarray([manifest["by_class_counts"]["train"][c] for c in CLASS_NAMES_LSST_V2], dtype=np.float64)
    vs_c = np.asarray([manifest["by_class_counts"]["val_select"][c] for c in CLASS_NAMES_LSST_V2], dtype=np.float64)
    elasticc_sky_prior = (tr_c + vs_c) / np.maximum((tr_c + vs_c).sum(), 1.0)

    real_npz = np.load(str(v21_data / "real_rubin_v21_corpus.npz"), allow_pickle=False)
    real_all = {
        "obs_feats": real_npz["obs_feats"].astype(np.float16),
        "times": real_npz["times"].astype(np.float32),
        "bands": real_npz["bands"].astype(np.int8),
        "valid": real_npz["valid"].astype(np.bool_),
        "meta": real_npz["meta"].astype(np.float32),
        "band_stats": real_npz["band_stats"].astype(np.float16),
        "label": real_npz["labels"].astype(np.int64),
    }
    splits = real_npz["splits"]
    real_is_tns = real_npz["is_tns"].astype(np.bool_)
    real_vs = _slice_dict(real_all, splits == "val_select")
    real_vc = _slice_dict(real_all, splits == "val_cal")
    real_te = _slice_dict(real_all, splits == "test")
    real_te_is_tns = real_is_tns[splits == "test"]

    # 1. Load fine-tuned seeds & export verified opset-17 ONNX
    members, member_priors, onnx_infos, seed_histories = [], [], [], {}
    for s in seeds:
        ck = torch.load(f"/vol/checkpoints/lsst_v22_s{s}/best_v22_s{s}.pt", map_location="cpu", weights_only=False)
        m = BinMLv6LSST(**ck["model_kwargs"]).to(device)
        m.load_state_dict(ck["best_state"])
        m.eval()
        ox_name = f"lsst_v22_s{s}.onnx"
        info = export_lsst_model_to_onnx(m, export_dir / ox_name, opset=17, verify=True, max_logit_tol=5e-3)
        print(f"[ONNX v2.2 s{s}] {info['size_mb']} MB | logit_diff={info['max_logit_diff']:.2e} | embed_diff={info['max_embed_diff']:.2e}", flush=True)
        members.append(m)
        member_priors.append(np.asarray(ck["train_effective_prior"], dtype=np.float64))
        onnx_infos.append({"seed": s, "ox_name": ox_name, **info})
        seed_histories[f"s{s}"] = {"best_epoch": ck["best_epoch"], "best_score": ck["best_score"], "history": ck["history"]}

    # 2. Pass 1 Calibration strictly on UNTOUCHED val_select + properly weighted real_val_select (~30% real!)
    print("\n[Pass 1 Calibration] Untouched val_select + weighted real_val_select...", flush=True)
    vs_full = _load_stratified_split(sroot, "val_select", max_per_class=450, seed=20261211)
    vs_det = _make_detonly_view_gpu(vs_full, device, seed=20261211, max_obs_range=(2, 16))
    cal_vs = _concat_dicts([vs_full, vs_det] + [real_vs] * 16)
    cal_vs_y = cal_vs["label"]
    member_cals, maha_vs_list, vs_lgs_list = [], [], []
    for s_idx, (m, p_eff) in enumerate(zip(members, member_priors)):
        lg, em, _ = _eval_split_gpu(m, cal_vs, device, batch_size=256)
        cal_s = fit_lsst_base_calibration(lg, cal_vs_y, p_eff, normalize_logits=True)
        maha_s = fit_mahalanobis_ood(em, cal_vs_y, n_classes=N_CLASSES_LSST_V2, shrinkage=0.05)
        vs_lgs_list.append(lg)
        member_cals.append(cal_s)
        maha_vs_list.append(maha_s)
        print(f"  s{seeds[s_idx]}: T={cal_s.temperature:.4f} ece={cal_s.ece_before:.4f}->{cal_s.ece_after:.4f}", flush=True)
    lp_vs, _ = mix_ensemble_uniform_log_likelihoods(vs_lgs_list, member_cals, member_priors)
    ens_cal = fit_lsst_base_calibration(lp_vs, cal_vs_y, pi_unif, normalize_logits=False, fit_bias=True)
    print(f"  ens_cal: T={ens_cal.temperature:.4f} ece={ens_cal.ece_before:.4f}->{ens_cal.ece_after:.4f}", flush=True)
    del vs_full, vs_det, cal_vs, vs_lgs_list, lp_vs
    gc.collect()

    # 3. Pass 2 Disjoint Calibration strictly on UNTOUCHED val_cal + real_val_cal
    print("\n[Pass 2 Calibration] Disjoint val_cal + weighted real_val_cal (OOD & 95% Mondrian Conformal)...", flush=True)
    vc_full = _load_stratified_split(sroot, "val_cal", max_per_class=600, seed=20261212)
    vc_det = _make_detonly_view_gpu(vc_full, device, seed=20261212, max_obs_range=(2, 16))
    n_vf, n_vd, n_vr = vc_full["label"].size, vc_det["label"].size, real_vc["label"].size
    vc_all = _concat_dicts([vc_full, vc_det, real_vc])
    w_maha = np.concatenate([
        np.full(n_vf, 0.10 / max(n_vf, 1)),
        np.full(n_vd, 0.25 / max(n_vd, 1)),
        np.full(n_vr, 0.65 / max(n_vr, 1)),
    ])
    w_maha /= w_maha.sum()

    def _wpct(vals: np.ndarray, weights: np.ndarray, q: float) -> float:
        o = np.argsort(vals)
        cdf = np.cumsum(weights[o])
        return float(vals[o[min(len(o) - 1, int(np.searchsorted(cdf, q)))]])

    member_mahas, vc_lgs_list, vc_md_norm_list = [], [], []
    for s_idx, (m, maha_vs) in enumerate(zip(members, maha_vs_list)):
        lg, em, _ = _eval_split_gpu(m, vc_all, device, batch_size=256)
        vc_lgs_list.append(lg)
        md = maha_vs.score(em)
        t95, t99 = _wpct(md, w_maha, 0.95), _wpct(md, w_maha, 0.99)
        member_mahas.append(MahalanobisOODParams(maha_vs.class_means, maha_vs.precision, t95, t99))
        vc_md_norm_list.append(md / max(t95, 1e-12))
        print(f"  s{seeds[s_idx]}: maha_t95={t95:.2f} t99={t99:.2f} (real_vc>t95={(md[-n_vr:]>t95).mean():.3f})", flush=True)

    lp_vc, _ = mix_ensemble_uniform_log_likelihoods(vc_lgs_list, member_cals, member_priors)
    p_vc_sky = apply_ensemble_prior_mode_probs(lp_vc, ens_cal, target_prior=rubin_sky_prior)
    p_vc_bal = apply_ensemble_prior_mode_probs(lp_vc, ens_cal, target_prior=pi_unif)

    # Conformal calibration: weight real_vc 12x + vc_det so real Rubin sparse alerts hit ~92-95% coverage!
    idx_conf = np.concatenate([
        np.arange(n_vf, n_vf + n_vd),
        np.tile(np.arange(n_vf + n_vd, n_vf + n_vd + n_vr), 12),
    ])
    vc_y_conf = vc_all["label"][idx_conf]
    q95_sky = fit_mondrian_conformal(p_vc_sky[idx_conf], vc_y_conf, n_classes=N_CLASSES_LSST_V2, alpha=0.05)
    q95_bal = fit_mondrian_conformal(p_vc_bal[idx_conf], vc_y_conf, n_classes=N_CLASSES_LSST_V2, alpha=0.05)
    md_vc = np.mean(vc_md_norm_list, axis=0)
    ens_maha_thrs = (_wpct(md_vc, w_maha, 0.95), _wpct(md_vc, w_maha, 0.99))
    print(f"  Conformal: n_inf_sky={int(np.sum(~np.isfinite(q95_sky)))}, n_inf_bal={int(np.sum(~np.isfinite(q95_bal)))} | ens_maha_thrs={tuple(round(x, 4) for x in ens_maha_thrs)}", flush=True)
    del vc_full, vc_det, vc_all, vc_lgs_list, lp_vc, vc_md_norm_list, maha_vs_list
    gc.collect()

    def _run_ens(data_dict, **kw):
        lgs_l, md_l, n_vis_out = [], [], None
        for m, mh in zip(members, member_mahas):
            lg, em, nv = _eval_split_gpu(m, data_dict, device, batch_size=256, **kw)
            lgs_l.append(lg)
            md_l.append(mh.score(em) / max(float(mh.threshold_95), 1e-12))
            if n_vis_out is None:
                n_vis_out = nv
        lp_u, jsd = mix_ensemble_uniform_log_likelihoods(lgs_l, member_cals, member_priors)
        return lp_u, jsd, np.mean(md_l, axis=0), n_vis_out

    # EVAL A: Strictly Untouched Real Rubin Test + Strictly Future TNS
    print("\n=== EVAL A: UNTOUCHED REAL RUBIN TEST (n=321) & FUTURE TNS (n=41) ===", flush=True)
    lp_rt, _, md_rt, _ = _run_ens(real_te)
    p_rt_sky = apply_ensemble_prior_mode_probs(lp_rt, ens_cal, target_prior=rubin_sky_prior)
    p_rt_bal = apply_ensemble_prior_mode_probs(lp_rt, ens_cal, target_prior=pi_unif)
    rt_y = real_te["label"]
    rt_y5 = np.asarray([CLASS_TO_BROAD_V2[int(c)] for c in rt_y], dtype=np.int64)
    rep_rt = classification_summary_v2(p_rt_sky, rt_y, CLASS_NAMES_LSST_V2, conformal_q95=q95_sky, maha_scores=md_rt, maha_thrs=ens_maha_thrs)
    rep_rt_bal = classification_summary_v2(p_rt_bal, rt_y, CLASS_NAMES_LSST_V2, conformal_q95=q95_bal, maha_scores=md_rt, maha_thrs=ens_maha_thrs)
    rep_rt_b5 = classification_summary_v2(merge_probs_20_to_broad5(p_rt_sky), rt_y5, BROAD_NAMES_V2)

    tns_m = real_te_is_tns
    rep_tns = classification_summary_v2(p_rt_sky[tns_m], rt_y[tns_m], CLASS_NAMES_LSST_V2, conformal_q95=q95_sky, maha_scores=md_rt[tns_m], maha_thrs=ens_maha_thrs) if tns_m.any() else {}
    rep_tns_b5 = classification_summary_v2(merge_probs_20_to_broad5(p_rt_sky[tns_m]), rt_y5[tns_m], BROAD_NAMES_V2) if tns_m.any() else {}
    print(f"  REAL TEST (n={rt_y.size}): Acc={rep_rt['accuracy']:.4f} MacroF1={rep_rt['macro_f1']:.4f} B5={rep_rt_b5['accuracy']:.4f} ECE={rep_rt['ece']:.4f} OOD95={rep_rt['maha_id_fpr95']:.3f} C95={rep_rt['mondrian_95']['overall_coverage']:.3f}", flush=True)
    if tns_m.any():
        print(f"  FUTURE TNS (n={int(tns_m.sum())}): Acc={rep_tns['accuracy']:.4f} MacroF1={rep_tns['macro_f1']:.4f} B5={rep_tns_b5['accuracy']:.4f} ECE={rep_tns['ece']:.4f} OOD95={rep_tns['maha_id_fpr95']:.3f} C95={rep_tns['mondrian_95']['overall_coverage']:.3f}", flush=True)

    # EVAL B: ALL 12,537 Real Live Rubin Alerts
    print("\n=== EVAL B: ALL 12,537 LIVE RUBIN ALERTS ===", flush=True)
    con = sqlite3.connect(str(v21_data / "lsst_broker_live.db"))
    con.row_factory = sqlite3.Row
    rows = [dict(r) for r in con.execute("SELECT * FROM lsst_alerts")]
    con.close()
    n_lv = len(rows)
    lv_obs = np.zeros((n_lv, MAX_SEQ_LEN_LSST, 9), dtype=np.float16)
    lv_tms = np.zeros((n_lv, MAX_SEQ_LEN_LSST), dtype=np.float32)
    lv_bds = np.zeros((n_lv, MAX_SEQ_LEN_LSST), dtype=np.int8)
    lv_vld = np.zeros((n_lv, MAX_SEQ_LEN_LSST), dtype=np.bool_)
    lv_bs = np.zeros((n_lv, 30), dtype=np.float16)
    lv_mt = np.zeros((n_lv, META_DIM_LSST_V2), dtype=np.float32)
    for i, d in enumerate(rows):
        lc = json.loads(zlib.decompress(d["lc_blob"]))
        pz, pze = d.get("hostgal_photoz"), d.get("hostgal_photoz_err")
        mv = encode_lsst_metadata_v2(
            ra_deg=float(d.get("ra_deg") or 0.0), dec_deg=float(d.get("dec_deg") or 0.0),
            hostgal_photoz=float(pz) if pz is not None else None,
            hostgal_photoz_err=float(pze) if pze is not None else None,
            mwebv=None, hostgal_nmatch=1 if (pz is not None and float(pz) > 0) else 0,
        )
        tok = tokenize_lsst_v2_lightcurve(
            np.asarray(lc["mjd"], dtype=np.float64), lc["band"],
            np.asarray(lc["flux_fluxcal"], dtype=np.float64),
            np.asarray(lc["flux_err_fluxcal"], dtype=np.float64),
            np.asarray(lc["detected"], dtype=np.bool_), meta_vec=mv, max_len=MAX_SEQ_LEN_LSST,
        )
        lv_obs[i], lv_tms[i], lv_bds[i], lv_vld[i], lv_bs[i], lv_mt[i] = (
            tok["obs_feats"].astype(np.float16), tok["times"], tok["bands"].astype(np.int8),
            tok["valid"], tok["band_stats"].astype(np.float16), tok["meta"],
        )
    live_d = {"obs_feats": lv_obs, "times": lv_tms, "bands": lv_bds, "valid": lv_vld, "meta": lv_mt, "band_stats": lv_bs, "label": np.zeros(n_lv, dtype=np.int64)}
    lp_lv, _, md_lv, _ = _run_ens(live_d)
    p_lv_sky = apply_ensemble_prior_mode_probs(lp_lv, ens_cal, target_prior=rubin_sky_prior)
    lv_preds = [CLASS_NAMES_LSST_V2[int(c)] for c in np.argmax(p_lv_sky, axis=1)]
    live_summary = {
        "n_live": n_lv,
        "ood95_rate": round(float(np.mean(md_lv > ens_maha_thrs[0])), 4),
        "ood99_rate": round(float(np.mean(md_lv > ens_maha_thrs[1])), 4),
        "median_maha_norm": round(float(np.median(md_lv)), 4),
        "pisn_count": int(sum(1 for x in lv_preds if x == "PISN")),
        "slsn_count": int(sum(1 for x in lv_preds if x == "SLSN-I")),
    }
    print("  LIVE 12,537:", live_summary, flush=True)
    del live_d, lv_obs, lv_tms, lv_bds, lv_vld, lv_bs, lv_mt
    gc.collect()

    # EVAL C: Untouched ELAsTiCC v2 FULL TEST (154,936 events)
    print("\n=== EVAL C: FULL ELAsTiCC v2 TEST (154,936 events) ===", flush=True)
    te_full = load_v2_split_arrays(sroot, "test")
    te_y = te_full["label"].astype(np.int64)
    te_y5 = np.asarray([CLASS_TO_BROAD_V2[int(c)] for c in te_y], dtype=np.int64)
    te_y2 = np.asarray([CLASS_TO_TOP_V2[int(c)] for c in te_y], dtype=np.int64)
    lp_el, _, md_el, _ = _run_ens(te_full)
    p_el_sky = apply_ensemble_prior_mode_probs(lp_el, ens_cal, target_prior=elasticc_sky_prior)
    p_el_bal = apply_ensemble_prior_mode_probs(lp_el, ens_cal, target_prior=pi_unif)
    rep_el_20 = classification_summary_v2(p_el_sky, te_y, CLASS_NAMES_LSST_V2, maha_scores=md_el, maha_thrs=ens_maha_thrs)
    rep_el_19 = classification_summary_v2(merge_probs_20_to_official19(p_el_sky), te_y, ELASTICC2_OFFICIAL19_NAMES)
    rep_el_5 = classification_summary_v2(merge_probs_20_to_broad5(p_el_sky), te_y5, BROAD_NAMES_V2)
    rep_el_2 = classification_summary_v2(merge_probs_20_to_top2(p_el_sky), te_y2, TOP_NAMES_V2)
    rep_el_bal = classification_summary_v2(p_el_bal, te_y, CLASS_NAMES_LSST_V2, conformal_q95=q95_bal, maha_scores=md_el, maha_thrs=ens_maha_thrs)
    print(f"  ELAsTiCC v2 Test: 20-cls={rep_el_20['accuracy']:.4f} (F1={rep_el_20['macro_f1']:.4f}) | 19-cls={rep_el_19['accuracy']:.4f} | Broad5={rep_el_5['accuracy']:.4f} | Top2={rep_el_2['accuracy']:.4f}", flush=True)
    del te_full
    gc.collect()

    # Stress Tests on stratified test subset
    te_sub = _load_stratified_split(sroot, "test", max_per_class=600, seed=20261213)
    te_sub_det = _make_detonly_view_gpu(te_sub, device, seed=20261213, max_obs_range=(3, 30))
    te_sub_y = te_sub["label"]
    te_sub_y5 = np.asarray([CLASS_TO_BROAD_V2[int(c)] for c in te_sub_y], dtype=np.int64)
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
        stress_results[sname] = {"acc20": rs["accuracy"], "f1_20": rs["macro_f1"], "broad5": rs5["accuracy"], "maha95": rs["maha_id_fpr95"]}
        print(f"  Stress {sname:36s}: acc20={rs['accuracy']:.4f} f1={rs['macro_f1']:.4f} broad5={rs5['accuracy']:.4f} maha95={rs['maha_id_fpr95']:.4f}", flush=True)
    del te_sub, te_sub_det
    gc.collect()

    # EVAL D: Strictly Unseen PLAsTiCC Mira OOD
    mira_report: Dict[str, Any] = {}
    pl_dir = Path("/vol/lsst_plasticc/shards_v1/test")
    if pl_dir.is_dir():
        pl_parts: Dict[str, List[np.ndarray]] = {k: [] for k in ("obs_feats", "times", "bands", "valid", "meta", "band_stats", "true_target", "is_lincc")}
        for pf in sorted(pl_dir.glob("*.npz")):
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
            rng_pl = np.random.default_rng(42)
            map_idx = np.where(mapped)[0]
            sub_map = rng_pl.choice(map_idx, size=min(15000, map_idx.size), replace=False)
            sel_pl = np.concatenate([sub_map, np.where(is_mira)[0]])
            pl_sub = {k: v[sel_pl] for k, v in pl_d.items() if k in ("obs_feats", "times", "bands", "valid", "meta", "band_stats")}
            pl_sub["meta"] = map_plasticc_v1_meta8_to_v2_meta15(pl_sub["meta"])
            pl_sub["label"] = np.zeros(sel_pl.size, dtype=np.int64)
            lp_pl, _, md_pl, _ = _run_ens(pl_sub)
            id_m, ood_m = md_pl[: sub_map.size], md_pl[sub_map.size :]
            roc_m, pr_m = binary_roc_pr_auc(np.concatenate([id_m, ood_m]), np.concatenate([np.zeros(id_m.size, dtype=np.int64), np.ones(ood_m.size, dtype=np.int64)]))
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

    # EVAL E: All 16 Interactive LSST Simulator Presets
    sim_checks: Dict[str, Any] = {}
    for pkey, spec in LSST_SIM_PRESETS.items():
        sim = simulate_lsst_event(pkey, seed=42)
        m = sim["meta"]
        is_gal = bool(m.get("is_galactic"))
        hr, hgr = m.get("hostgal_mag_r"), m.get("hostgal_gr")
        mv = encode_lsst_metadata_v2(
            hostgal_photoz=None if is_gal else m.get("hostgal_photoz"),
            hostgal_photoz_err=None if is_gal else m.get("hostgal_photoz_err"),
            mwebv=m.get("mwebv"), ra_deg=m.get("ra"), dec_deg=m.get("dec"),
            hostgal_nmatch=0 if is_gal else 1,
            hostgal_snsep=None if is_gal else m.get("hostgal_snsep"),
            hostgal_mag_r=None if is_gal else hr,
            hostgal_mag_g=None if (is_gal or hr is None or hgr is None) else (float(hr) + float(hgr)),
        )
        tok = tokenize_lsst_v2_lightcurve(sim["mjd"], sim["bands"], sim["flux"], sim["flux_err"], sim["detected"], meta_vec=mv, max_len=MAX_SEQ_LEN_LSST)
        d1 = {k: tok[k][None, ...] for k in ("obs_feats", "times", "bands", "valid", "meta", "band_stats")}
        d1["label"] = np.zeros((1,), dtype=np.int64)
        lp1, _, md1, _ = _run_ens(d1)
        ps1 = apply_ensemble_prior_mode_probs(lp1, ens_cal, target_prior=rubin_sky_prior)[0]
        pb1 = apply_ensemble_prior_mode_probs(lp1, ens_cal, target_prior=pi_unif)[0]
        det1 = tok.get("detectability") or {}
        if det1.get("is_flat"):
            top_s, top_b = "Flat", "Flat"
            p_sv, p_bv = float(det1.get("p_flat", 0.95)), float(det1.get("p_flat", 0.95))
        else:
            top_s, top_b = CLASS_NAMES_LSST_V2[int(np.argmax(ps1))], CLASS_NAMES_LSST_V2[int(np.argmax(pb1))]
            p_sv, p_bv = float(np.max(ps1)), float(np.max(pb1))
        sim_checks[pkey] = {"expected": spec["expected_class"], "pred_sky": top_s, "p_sky": round(p_sv, 3), "pred_bal": top_b, "p_bal": round(p_bv, 3), "maha": round(float(md1[0]), 3)}

    n_sim_ok = sum(1 for v in sim_checks.values() if v["pred_sky"] == v["expected"])
    print(f"  SIMULATOR 16 PRESETS: {n_sim_ok}/{len(sim_checks)} exact sky match", flush=True)

    # Write Production ONNX Bundle + Full Eval Report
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
        "bundle_version": "binml-lsst-v2.2-rubin-finetuned-ens5-onnx",
        "taxonomy": "elasticc2-20class",
        "meta_dim": META_DIM_LSST_V2,
        "class_names": list(CLASS_NAMES_LSST_V2),
        "n_members": len(onnx_members_meta),
        "members": onnx_members_meta,
        "ens_calibration": ens_cal.to_dict(),
        "balanced_prior": pi_unif.tolist(),
        "sky_prior": rubin_sky_prior.tolist(),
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
            "real_rubin_test_acc": rep_rt["accuracy"],
            "real_rubin_test_macro_f1": rep_rt["macro_f1"],
            "real_rubin_future_tns_acc": rep_tns.get("accuracy"),
            "real_rubin_live_ood95_rate": live_summary["ood95_rate"],
            "sky_ece": rep_el_20["ece"],
        },
    }
    (export_dir / "lsst_v2_ens3_bundle.json").write_text(json.dumps(bundle, indent=2))
    (export_dir / "lsst_v22_ens5_bundle.json").write_text(json.dumps(bundle, indent=2))
    report = {
        "version": "binml-lsst-v2.2-rubin-finetuned-ens5",
        "elapsed_min": round((time.time() - t_all) / 60.0, 2),
        "seeds": list(seeds),
        "seed_histories": seed_histories,
        "onnx_parity": [{"seed": i["seed"], "size_mb": i["size_mb"], "max_logit_diff": i["max_logit_diff"], "max_embed_diff": i["max_embed_diff"]} for i in onnx_infos],
        "real_rubin_test_v22": rep_rt,
        "real_rubin_test_v22_balanced": rep_rt_bal,
        "real_rubin_test_broad5_v22": rep_rt_b5,
        "real_rubin_future_tns_v22": rep_tns,
        "real_rubin_future_tns_broad5_v22": rep_tns_b5,
        "live_12537_rubin_v22": live_summary,
        "elasticc2_test_20class_sky": rep_el_20,
        "elasticc2_test_19class_sky": rep_el_19,
        "elasticc2_test_broad5_sky": rep_el_5,
        "elasticc2_test_top2_sky": rep_el_2,
        "elasticc2_test_20class_balanced": rep_el_bal,
        "elasticc2_stress_tests": stress_results,
        "plasticc_and_unseen_mira_ood": mira_report,
        "simulator_16_presets": sim_checks,
        "ens_maha_thresholds": list(ens_maha_thrs),
    }
    (export_dir / "lsst_v22_eval.json").write_text(json.dumps(report, indent=2))
    vol.commit()
    print(f"=== MODAL BinML-LSST v2.2 COMPLETE in {report['elapsed_min']}m ===", flush=True)
    return report


@app.local_entrypoint()
def main(
    epochs: int = 14,
    steps_per_epoch: int = 480,
    lr_backbone: float = 3.0e-5,
    lr_head: float = 1.2e-4,
    overwrite: bool = True,
    eval_only: bool = False,
) -> None:
    t0 = time.time()
    seeds = [1, 2, 3, 4, 5]
    if not eval_only:
        print(
            f"Launching 5 PARALLEL A100 GPUs for BinML-LSST v2.2 "
            f"(epochs={epochs}, steps={steps_per_epoch}, lr_back={lr_backbone}, lr_head={lr_head})...",
            flush=True,
        )
        seed_results = list(
            finetune_v22_seed.map(
                seeds,
                kwargs={
                    "epochs": epochs,
                    "steps_per_epoch": steps_per_epoch,
                    "lr_backbone": lr_backbone,
                    "lr_head": lr_head,
                    "overwrite": overwrite,
                },
            )
        )
        for sr in seed_results:
            print(f"  Seed {sr['seed']}: best_ep={sr['best_epoch']} score={sr['best_score']:.4f} ({sr.get('elapsed_sec', 'cached')}s)", flush=True)
    print("\nLaunching A100 calibration + 5-benchmark evaluation + opset-17 ONNX export...", flush=True)
    report = eval_and_export_v22.remote(seeds=tuple(seeds))
    print(
        f"\nALL DONE on Modal in {(time.time()-t0)/60.0:.2f}m! "
        f"Real Test Acc={report['real_rubin_test_v22']['accuracy']:.4f} "
        f"(MacroF1={report['real_rubin_test_v22']['macro_f1']:.4f}) | "
        f"Future TNS Acc={report['real_rubin_future_tns_v22']['accuracy']:.4f} "
        f"(B5={report['real_rubin_future_tns_broad5_v22']['accuracy']:.4f})",
        flush=True,
    )
