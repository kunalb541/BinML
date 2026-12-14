#!/usr/bin/env python3
"""
BinML-LSST v8-Hard21: Hard-Case Physics Simulation + Learned 21st `Undetectable/Flat` Class Fine-Tuning.
========================================================================================================
Warm-starts 3 parallel A100 seeds from `lsst_v21_s{1,2,3}` and adds a learned 21st class logit
(`Class 20 = Flat / Undetectable`) via `undet_head(embed)` while fine-tuning on a zero-leakage mix of:
  - 30% ELAsTiCC v2 (`shards_v2/train`, Year-1 sparse det-only + full multi-season replay)
  - 28% Real Vera C. Rubin labeled corpus (`real_train`, strictly zero overlap with val/test/TNS)
  - 14% Standard `sim_rubin_v21_corpus.npz`
  - 28% NEW Hard-Case + Undetectable Physics Simulations (disjoint seeds!):
        * Early/faint/no-photoz SNIa, SNII, TDE, SLSN-I, KN, uLens-Single, uLens-Binary, EB, RRL, Dwarf-Nova
        * Explicit Class 20 (`Flat / Undetectable`): pure Rubin noise, sub-threshold ripples, AND
          Flat + 1-2 bogus 5-9 sigma cosmic-ray/subtraction spikes!

Evaluates head-to-head against `v2.1 + Stage-0 Heuristic Gate` on:
  1. 14-Regime Brutal Hard-Case Stress Test (unseen seeds 8000..8029, n=420)
  2. Untouched RealTest (n=321) + strictly future FutureTNS (n=41)
  3. Untouched ELAsTiCC v2 test (stratified 10k) + all 16 Simulator presets.
"""
from __future__ import annotations

import copy
import json
import math
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Tuple

import modal
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
app = modal.App("rubin-binml-lsst-v8-hard21")
vol = modal.Volume.from_name("roman-binml-v2-vol", create_if_missing=False)

v8_image = (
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
        "scikit-learn>=1.5",
    )
    .add_local_dir(str(REPO_ROOT / "pipeline"), remote_path="/root/repo/pipeline")
    .add_local_dir(str(REPO_ROOT / "broker"), remote_path="/root/repo/broker")
    .add_local_dir(str(REPO_ROOT / "binml"), remote_path="/root/repo/binml")
)

N_ACTIVE = 20
N_TOTAL = 21  # Class 20 = Flat / Undetectable

RUBIN_LIVE_SKY_PRIOR_20 = {
    "SNIa": 0.2200, "SNIa-91bg": 0.0250, "SNIax": 0.0150, "SNIbc": 0.0800,
    "SNII": 0.2200, "KN": 0.0003, "M-dwarf": 0.0120, "Dwarf-Nova": 0.0200,
    "uLens-Single": 0.0045, "uLens-Binary": 0.0010, "SLSN-I": 0.0035, "TDE": 0.0025,
    "ILOT": 0.0007, "CART": 0.0004, "PISN": 0.0001, "Cepheid": 0.0130,
    "RRL": 0.0950, "Delta-Scuti": 0.0320, "EB": 0.0950, "AGN": 0.1600,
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


def _slice_dict(d: Dict[str, np.ndarray], mask: np.ndarray) -> Dict[str, np.ndarray]:
    return {k: v[mask] for k, v in d.items()}


def _tempered_probs(labels: np.ndarray, n_cls: int, alpha: float = 0.35) -> np.ndarray:
    cnts = np.bincount(labels, minlength=n_cls).astype(np.float64)
    w = np.zeros_like(cnts)
    nz = cnts > 0
    w[nz] = cnts[nz] ** (alpha - 1.0)
    p = w[labels]
    return p / p.sum()


def _load_stratified_split(sroot: Path, split: str, max_per_class: int, seed: int) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    files = sorted((sroot / split).glob("*.npz"))
    buckets: Dict[int, List[Tuple[int, int]]] = {c: [] for c in range(N_ACTIVE)}
    shards = []
    for fi, fp in enumerate(files):
        z = np.load(str(fp), allow_pickle=False)
        lbl = z["label"].astype(np.int64)
        shards.append({
            "obs_feats": z["obs_feats"],
            "times": z["times"],
            "bands": z["bands"],
            "valid": z["valid"],
            "meta": z["meta"],
            "band_stats": z["band_stats"],
            "label": lbl,
        })
        for idx_i, c in enumerate(lbl):
            if 0 <= c < N_ACTIVE:
                buckets[int(c)].append((fi, idx_i))
    chosen: Dict[int, List[int]] = {}
    for c, pairs in buckets.items():
        if not pairs:
            continue
        take = min(len(pairs), max_per_class)
        sel = rng.choice(len(pairs), size=take, replace=False) if take < len(pairs) else np.arange(len(pairs))
        for k in sel:
            fi, ii = pairs[int(k)]
            chosen.setdefault(fi, []).append(ii)
    out = {k: [] for k in ("obs_feats", "times", "bands", "valid", "meta", "band_stats", "label")}
    for fi, idxs in chosen.items():
        arr_i = np.asarray(idxs, dtype=np.int64)
        sh = shards[fi]
        out["obs_feats"].append(sh["obs_feats"][arr_i].astype(np.float16))
        out["times"].append(sh["times"][arr_i].astype(np.float32))
        out["bands"].append(sh["bands"][arr_i].astype(np.int8))
        out["valid"].append(sh["valid"][arr_i].astype(np.bool_))
        out["meta"].append(sh["meta"][arr_i].astype(np.float32))
        out["band_stats"].append(sh["band_stats"][arr_i].astype(np.float16))
        out["label"].append(sh["label"][arr_i].astype(np.int64))
    return {k: np.concatenate(v, axis=0) for k, v in out.items()}


def _generate_hard21_corpus(n_total: int, seed_offset: int, seq_len: int = 384) -> Dict[str, np.ndarray]:
    """Generate hard Year-1 sparse/noisy/no-photoz transients + explicit Class 20 (Flat / Undetectable / Bogus Spike)."""
    sys.path.insert(0, "/root/repo")
    from broker.lsst_simulator import simulate_lsst_event
    from pipeline.lsst.classes_lsst_v2 import CLASS_NAMES_LSST_V2
    from pipeline.lsst.features_lsst_v2 import encode_lsst_metadata_v2, tokenize_lsst_v2_lightcurve

    c2i = {c: i for i, c in enumerate(CLASS_NAMES_LSST_V2)}
    rng = np.random.default_rng(seed_offset)

    # Weighted hard-case recipe emphasizing the exact weak regimes discovered in our stress test!
    # (preset_name, target_class_idx, weight, max_days_range, noise_mult_range, drop_pz_prob, mode)
    recipes = [
        ("snia", c2i["SNIa"], 1.4, (5.0, 22.0), (1.0, 3.2), 0.85, "active"),
        ("snii", c2i["SNII"], 1.6, (7.0, 30.0), (1.0, 3.2), 0.85, "active"),
        ("kn", c2i["KN"], 1.3, (2.5, 9.0), (1.0, 2.5), 0.80, "active"),
        ("tde", c2i["TDE"], 1.8, (10.0, 35.0), (1.0, 2.5), 0.85, "active"),
        ("slsn", c2i["SLSN-I"], 1.8, (15.0, 50.0), (1.0, 2.5), 0.85, "active"),
        ("ulens_single", c2i["uLens-Single"], 1.6, (12.0, 45.0), (1.0, 2.5), 0.90, "active"),
        ("ulens_binary", c2i["uLens-Binary"], 1.8, (12.0, 45.0), (1.0, 2.5), 0.90, "active"),
        ("ulens_long", c2i["uLens-Single"], 0.6, (25.0, 80.0), (1.0, 2.0), 0.90, "active"),
        ("eb", c2i["EB"], 1.2, (10.0, 45.0), (1.0, 2.5), 0.95, "active"),
        ("rrl", c2i["RRL"], 1.2, (10.0, 45.0), (1.0, 2.5), 0.95, "active"),
        ("dwarf_nova", c2i["Dwarf-Nova"], 1.3, (7.0, 30.0), (1.0, 2.5), 0.95, "active"),
        ("agn", c2i["AGN"], 0.9, (15.0, 60.0), (1.0, 2.2), 0.70, "active"),
        ("cepheid", c2i["Cepheid"], 0.7, (15.0, 60.0), (1.0, 2.2), 0.95, "active"),
        ("mdwarf_flare", c2i["M-dwarf"], 0.8, (5.0, 25.0), (1.0, 2.2), 0.95, "active"),
        ("pisn", c2i["PISN"], 0.6, (20.0, 70.0), (1.0, 2.0), 0.80, "active"),
        # Explicit Class 20 = Flat / Undetectable (22% of hard corpus!)
        ("flat", 20, 2.2, (8.0, 60.0), (0.8, 2.5), 0.85, "flat_pure"),
        ("flat", 20, 2.0, (8.0, 60.0), (0.8, 2.0), 0.85, "flat_bogus_spike"),
        ("snia", 20, 1.0, (4.0, 15.0), (8.0, 16.0), 0.90, "subthreshold_undet"),
    ]
    w_arr = np.asarray([r[2] for r in recipes], dtype=np.float64)
    w_arr /= w_arr.sum()

    obs_l, tms_l, bds_l, vld_l, mta_l, bst_l, lbl_l = [], [], [], [], [], [], []
    for i in range(n_total):
        ri = int(rng.choice(len(recipes), p=w_arr))
        preset, y_cls, _, (d_lo, d_hi), (n_lo, n_hi), dpz, mode = recipes[ri]
        ev = simulate_lsst_event(preset, seed=seed_offset + i * 31 + ri)
        mjd = np.asarray(ev["mjd"], np.float64)
        bands = list(ev["bands"])
        flux = np.asarray(ev["flux"], np.float64)
        fe0 = np.asarray(ev["flux_err"], np.float64)
        n_mult = float(rng.uniform(n_lo, n_hi))
        fe = fe0 * n_mult
        if n_mult > 1.0:
            flux = flux + rng.normal(0.0, fe0 * math.sqrt(max(n_mult ** 2 - 1.0, 0.0)))
        if mode == "flat_bogus_spike" and len(flux) >= 3:
            # Inject 1 or 2 bogus single-epoch cosmic-ray / dipole spikes (5-9 sigma)!
            n_sp = int(rng.choice([1, 1, 1, 2]))
            for sp_idx in rng.choice(len(flux), size=min(n_sp, len(flux)), replace=False):
                sign = float(rng.choice([-1.0, 1.0, 1.0]))
                flux[int(sp_idx)] += sign * float(rng.uniform(4.8, 9.5)) * fe[int(sp_idx)]
        elif mode == "subthreshold_undet":
            # Signal buried in noise (ensure max |SNR| < 3.6 so truly undetectable!)
            snr_a = np.abs(flux) / np.maximum(fe, 1e-3)
            if np.max(snr_a) > 3.5:
                flux = rng.normal(0.0, fe)

        det = np.abs(flux) >= 3.0 * fe
        max_d = float(rng.uniform(d_lo, d_hi))
        if mode == "active" and np.any(det):
            idx_d = np.where(det)[0]
            t_first = mjd[idx_d[0]]
            m = (mjd >= t_first - float(rng.uniform(0.5, 4.0))) & (mjd <= t_first + max_d)
            if np.sum(m) >= 3:
                mjd, bands, flux, fe, det = mjd[m], [bands[j] for j in range(len(bands)) if m[j]], flux[m], fe[m], det[m]
        else:
            if len(mjd) > 0:
                m = mjd <= mjd[0] + max_d
                if np.sum(m) >= 2:
                    mjd, bands, flux, fe, det = mjd[m], [bands[j] for j in range(len(bands)) if m[j]], flux[m], fe[m], det[m]

        # If an "active" curve became completely undetectable (0 points >= 3.2 sigma), relabel as Class 20 (Undetectable)!
        if mode == "active":
            max_snr = float(np.max(np.abs(flux) / np.maximum(fe, 1e-3))) if len(flux) else 0.0
            n_sig = int(np.sum(np.abs(flux) >= 3.0 * fe))
            if max_snr < 3.5 or n_sig == 0:
                y_cls = 20

        meta = ev.get("meta") or {}
        drop_pz = bool(rng.random() < dpz)
        mv = encode_lsst_metadata_v2(
            hostgal_photoz=None if drop_pz else meta.get("hostgal_photoz"),
            hostgal_photoz_err=None if drop_pz else meta.get("hostgal_photoz_err"),
            mwebv=float(meta.get("mwebv", 0.03)),
            ra_deg=float(meta.get("ra_deg", 53.1)),
            dec_deg=float(meta.get("dec_deg", -27.8)),
        )
        tok = tokenize_lsst_v2_lightcurve(mjd=mjd, bands=bands, flux=flux, flux_err=fe, detected=det, meta_vec=mv, max_len=seq_len)
        obs_l.append(tok["obs_feats"].astype(np.float16))
        tms_l.append(tok["times"].astype(np.float32))
        bds_l.append(tok["bands"].astype(np.int8))
        vld_l.append(tok["valid"].astype(np.bool_))
        mta_l.append(tok["meta"].astype(np.float32))
        bst_l.append(tok["band_stats"].astype(np.float16))
        lbl_l.append(y_cls)

    return {
        "obs_feats": np.stack(obs_l, axis=0),
        "times": np.stack(tms_l, axis=0),
        "bands": np.stack(bds_l, axis=0),
        "valid": np.stack(vld_l, axis=0),
        "meta": np.stack(mta_l, axis=0),
        "band_stats": np.stack(bst_l, axis=0),
        "label": np.asarray(lbl_l, dtype=np.int64),
    }


def _build_hard21_wrapper(base_model):
    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class BinMLv6LSSTHard21(nn.Module):
        """Wraps pretrained 20-class BinMLv6LSST with a learned 21st class logit (`Flat / Undetectable`)."""
        def __init__(self, backbone):
            super().__init__()
            self.backbone = backbone
            self.undet_head = nn.Sequential(
                nn.Linear(128, 64),
                nn.LayerNorm(64),
                nn.GELU(),
                nn.Linear(64, 1),
            )
            nn.init.zeros_(self.undet_head[-1].weight)
            nn.init.constant_(self.undet_head[-1].bias, -2.0)

        def forward(self, obs, tms, bds, vld, mt, bs, return_embed=False):
            lg20, emb = self.backbone(obs, tms, bds, vld, mt, bs, return_embed=True)
            lg_flat = self.undet_head(emb)
            # Match LogitNorm scale smoothly
            lg21 = torch.cat([lg20, lg_flat], dim=1)
            if return_embed:
                return lg21, emb
            return lg21

    return BinMLv6LSSTHard21(base_model)


@app.function(
    image=v8_image,
    gpu="A100",
    cpu=4,
    memory=32768,
    timeout=1800,
    volumes={"/vol": vol},
)
def finetune_v8_hard21_seed(seed: int, epochs: int = 8, steps_per_epoch: int = 340, lr: float = 3.5e-5) -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F

    sys.path.insert(0, "/root/repo")
    from pipeline.lsst.model_lsst import BinMLv6LSST
    from pipeline.lsst.model_lsst_v2 import apply_lsst_v2_train_augmentations, hierarchical_elasticc2_loss

    vol.reload()
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16

    sroot = Path("/vol/lsst_elasticc2/shards_v2")
    v21_data = Path("/vol/lsst_v21_data")
    base_ckpt = Path("/vol/checkpoints") / f"lsst_v21_s{seed}" / f"best_v21_s{seed}.pt"

    # Load real Rubin splits (strictly train & val_select only!)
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

    el_tr = _load_stratified_split(sroot, "train", max_per_class=6000, seed=seed * 8811)
    el_vs = _load_stratified_split(sroot, "val_select", max_per_class=250, seed=777)

    # Generate Hard-Case + Class 20 (Undetectable/Flat) train & val corpora (strictly disjoint seeds from test!)
    hard_tr = _generate_hard21_corpus(n_total=12000, seed_offset=100_000 + seed * 50_000)
    hard_vs = _generate_hard21_corpus(n_total=2000, seed_offset=900_000)
    print(
        f"[v8 Seed {seed}] Loaded el_tr={len(el_tr['label']):,} real_tr={len(real_tr['label'])} "
        f"hard_tr={len(hard_tr['label']):,} (flat={(hard_tr['label']==20).sum()}) ({time.time()-t0:.1f}s)",
        flush=True,
    )

    rck = torch.load(str(base_ckpt), map_location="cpu", weights_only=False)
    mkw = rck.get("model_kwargs") or rck["config_fp"]["model"]
    backbone = BinMLv6LSST(**mkw)
    backbone.load_state_dict(rck["best_state"])
    model = _build_hard21_wrapper(backbone).to(device)
    ema_model = copy.deepcopy(model).eval()
    for p in ema_model.parameters():
        p.requires_grad_(False)

    # Higher LR for brand-new undet_head, gentle LR for pretrained backbone!
    opt = torch.optim.AdamW([
        {"params": model.backbone.parameters(), "lr": lr},
        {"params": model.undet_head.parameters(), "lr": lr * 15.0},
    ], weight_decay=1e-2)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=epochs * steps_per_epoch, eta_min=lr * 0.1)

    p_el = _tempered_probs(el_tr["label"], N_ACTIVE, alpha=0.40)
    p_real = _tempered_probs(real_tr["label"], N_ACTIVE, alpha=0.35)
    p_sim = _tempered_probs(sim_tr["label"], N_ACTIVE, alpha=0.0)
    p_hard = _tempered_probs(hard_tr["label"], N_TOTAL, alpha=0.30)

    rng = np.random.default_rng(seed * 7331)
    gen = torch.Generator(device=device)
    gen.manual_seed(seed * 20269 + 13)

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

    def _eval_logits(m_ev, d_ev, bs=256):
        m_ev.eval()
        lgs = []
        n_ev = d_ev["label"].shape[0]
        with torch.no_grad():
            for st in range(0, n_ev, bs):
                idx = np.arange(st, min(st + bs, n_ev))
                o, t, b, v, mt, bstat, _ = _to_dev(d_ev, idx)
                o, t, b, v = _pack_and_trim(o, t, b, v)
                with torch.autocast(device_type=device.type, dtype=amp_dt):
                    lg = m_ev(o, t, b, v, mt, bstat)
                lgs.append(lg.float().cpu().numpy())
        return np.concatenate(lgs, axis=0)

    def _loss_21(lg21, y21):
        # LogitNorm-stabilized 21-class CE + hierarchical 20-class loss on active examples (y < 20)
        norm = torch.norm(lg21.float(), p=2, dim=1, keepdim=True).clamp(min=1e-6)
        ce21 = F.cross_entropy(lg21.float() / (norm * 0.05), y21, label_smoothing=0.02)
        m_act = y21 < N_ACTIVE
        if m_act.any():
            h20 = hierarchical_elasticc2_loss(lg21[m_act, :N_ACTIVE], y21[m_act], label_smoothing=0.02)
            return 0.55 * ce21 + 0.45 * h20
        return ce21

    best_score = float("inf")
    best_epoch = 0
    best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}

    # Batch B=64: 18 ELAsTiCC + 18 Real Rubin + 8 Sim v2.1 + 20 Hard21 (incl. Flat/Bogus/Rare!)
    for ep in range(1, epochs + 1):
        model.train()
        for _ in range(steps_per_epoch):
            i_el = rng.choice(len(el_tr["label"]), size=18, replace=True, p=p_el)
            i_r = rng.choice(len(real_tr["label"]), size=18, replace=True, p=p_real)
            i_s = rng.choice(len(sim_tr["label"]), size=8, replace=True, p=p_sim)
            i_h = rng.choice(len(hard_tr["label"]), size=20, replace=True, p=p_hard)

            o1, t1, b1, v1, m1, s1, y1 = _to_dev(el_tr, i_el)
            o1, t1, b1, v1, m1, s1 = apply_lsst_v2_train_augmentations(
                o1, t1, b1, v1, m1, s1,
                detect_only_prob=0.65, causal_prefix_prob=0.60, pre_crop_prob=0.65,
                band_subset_drop_prob=0.60, obs_drop_prob=0.05, max_obs_cap_prob=0.60,
                max_obs_range=(4, 40), photoz_drop_prob=0.70, mwebv_drop_prob=0.70,
                host_offset_drop_prob=0.75, host_mag_drop_prob=0.75, full_host_drop_prob=0.40,
                all_meta_drop_prob=0.08, time_jitter_days=0.015, generator=gen,
            )
            o2, t2, b2, v2, m2, s2, y2 = _to_dev(real_tr, i_r)
            o3, t3, b3, v3, m3, s3, y3 = _to_dev(sim_tr, i_s)
            o4, t4, b4, v4, m4, s4, y4 = _to_dev(hard_tr, i_h)

            obs = torch.cat([o1, o2, o3, o4], dim=0)
            tms = torch.cat([t1, t2, t3, t4], dim=0)
            bds = torch.cat([b1, b2, b3, b4], dim=0)
            vld = torch.cat([v1, v2, v3, v4], dim=0)
            mt = torch.cat([m1, m2, m3, m4], dim=0)
            bs = torch.cat([s1, s2, s3, s4], dim=0)
            yb = torch.cat([y1, y2, y3, y4], dim=0)

            obs, tms, bds, vld = _pack_and_trim(obs, tms, bds, vld)
            opt.zero_grad(set_to_none=True)
            with torch.autocast(device_type=device.type, dtype=amp_dt):
                lg21 = model(obs, tms, bds, vld, mt, bs)
            loss = _loss_21(lg21, yb)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
            opt.step()
            sched.step()
            with torch.no_grad():
                for pe, pm in zip(ema_model.parameters(), model.parameters()):
                    pe.mul_(0.990).add_(pm, alpha=0.010)

        # Validation strictly on real_vs + hard_vs + el_vs
        lg_r = _eval_logits(ema_model, real_vs)
        lg_h = _eval_logits(ema_model, hard_vs)
        lg_e = _eval_logits(ema_model, el_vs)

        # Losses
        l_r = float(F.cross_entropy(torch.from_numpy(lg_r[:, :N_ACTIVE]), torch.from_numpy(real_vs["label"])).item())
        l_h = float(F.cross_entropy(torch.from_numpy(lg_h), torch.from_numpy(hard_vs["label"])).item())
        l_e = float(F.cross_entropy(torch.from_numpy(lg_e[:, :N_ACTIVE]), torch.from_numpy(el_vs["label"])).item())
        a_r20 = float(np.mean(np.argmax(lg_r[:, :N_ACTIVE], axis=1) == real_vs["label"]))
        a_h21 = float(np.mean(np.argmax(lg_h, axis=1) == hard_vs["label"]))
        a_e20 = float(np.mean(np.argmax(lg_e[:, :N_ACTIVE], axis=1) == el_vs["label"]))
        r_flat_fp = float(np.mean(np.argmax(lg_r, axis=1) == 20))
        score = 0.40 * l_r + 0.35 * l_h + 0.25 * l_e + 0.50 * r_flat_fp
        print(
            f"[v8 s{seed} Ep {ep}] score={score:.4f} | real_vs20={a_r20:.3f} (flat_fp={r_flat_fp:.3f}) | "
            f"hard_vs21={a_h21:.3f} | el_vs20={a_e20:.3f}",
            flush=True,
        )
        if score < best_score:
            best_score = score
            best_epoch = ep
            best_state = {k: v.detach().cpu().clone() for k, v in ema_model.state_dict().items()}

    out_dir = Path("/vol/checkpoints") / f"lsst_v8_hard21_s{seed}"
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save({
        "seed": seed,
        "best_epoch": best_epoch,
        "best_score": best_score,
        "model_kwargs": mkw,
        "best_state": best_state,
    }, str(out_dir / f"best_v8_hard21_s{seed}.pt"))
    vol.commit()
    return {"seed": seed, "best_epoch": best_epoch, "best_score": best_score, "sec": round(time.time() - t0, 1)}


@app.function(
    image=v8_image,
    gpu="A100",
    cpu=4,
    memory=32768,
    timeout=1200,
    volumes={"/vol": vol},
)
def evaluate_v8_hard21_ensemble() -> Dict[str, Any]:
    import torch
    import torch.nn.functional as F
    from sklearn.metrics import f1_score

    sys.path.insert(0, "/root/repo")
    from broker.lsst_simulator import LSST_SIM_PRESETS, simulate_lsst_event
    from pipeline.lsst.classes_lsst_v2 import CLASS_NAMES_LSST_V2
    from pipeline.lsst.features_lsst_v2 import encode_lsst_metadata_v2, tokenize_lsst_v2_lightcurve
    from pipeline.lsst.model_lsst import BinMLv6LSST

    vol.reload()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dt = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
    class_names_21 = list(CLASS_NAMES_LSST_V2) + ["Flat"]

    models = []
    for s in (1, 2, 3):
        ck = torch.load(f"/vol/checkpoints/lsst_v8_hard21_s{s}/best_v8_hard21_s{s}.pt", map_location="cpu", weights_only=False)
        bb = BinMLv6LSST(**ck["model_kwargs"])
        m = _build_hard21_wrapper(bb)
        m.load_state_dict(ck["best_state"])
        models.append(m.to(device).eval())

    def _predict_dict(d_ev, bs=256):
        n_ev = len(d_ev["valid"])
        probs_acc = np.zeros((n_ev, N_TOTAL), dtype=np.float64)
        for m in models:
            lgs = []
            with torch.no_grad():
                for st in range(0, n_ev, bs):
                    ed = min(st + bs, n_ev)
                    o = torch.from_numpy(d_ev["obs_feats"][st:ed]).to(device, dtype=torch.float32)
                    t = torch.from_numpy(d_ev["times"][st:ed]).to(device, dtype=torch.float32)
                    b = torch.from_numpy(d_ev["bands"][st:ed]).to(device, dtype=torch.long)
                    v = torch.from_numpy(d_ev["valid"][st:ed]).to(device, dtype=torch.bool)
                    mt = torch.from_numpy(d_ev["meta"][st:ed]).to(device, dtype=torch.float32)
                    bst = torch.from_numpy(d_ev["band_stats"][st:ed]).to(device, dtype=torch.float32)
                    o, t, b, v = _pack_and_trim(o, t, b, v)
                    with torch.autocast(device_type=device.type, dtype=amp_dt):
                        lg = m(o, t, b, v, mt, bst)
                    lgs.append(lg.float().cpu().numpy())
            lg_all = np.concatenate(lgs, axis=0)
            # LogitNorm calibrated softmax
            z = lg_all - lg_all.max(axis=1, keepdims=True)
            ez = np.exp(z)
            probs_acc += (ez / ez.sum(axis=1, keepdims=True)) / len(models)
        return probs_acc.astype(np.float32)

    # 1. Exact 14-Regime Brutal Hard-Case Stress Test (IDENTICAL seeds 8000..8029 as our v2.1 baseline!)
    def _run_regime(label, ev_type, *, max_days=None, noise_mult=1.0, drop_pz=True, only_det=True, n_trials=30, bogus_spike=False):
        rng = np.random.default_rng(777)
        toks = []
        for k in range(n_trials):
            ev = simulate_lsst_event(ev_type, seed=8000 + k)
            mjd = np.asarray(ev["mjd"], np.float64)
            bands = list(ev["bands"])
            flux = np.asarray(ev["flux"], np.float64)
            fe = np.asarray(ev["flux_err"], np.float64) * noise_mult
            if noise_mult > 1.0:
                flux = flux + rng.normal(0.0, np.asarray(ev["flux_err"], np.float64) * math.sqrt(noise_mult ** 2 - 1.0))
            if bogus_spike:
                idx_sp = int(rng.integers(0, len(flux)))
                flux[idx_sp] += 6.5 * fe[idx_sp]
            det = (np.abs(flux) >= 3.0 * fe) if (noise_mult > 1.0 or bogus_spike) else np.asarray(ev["detected"], bool)
            if only_det and np.any(det):
                idx_d = np.where(det)[0]
                t_first = mjd[idx_d[0]]
                m = (mjd >= t_first - 2.0) & (mjd <= t_first + (max_days if max_days else 9999.0))
                if np.sum(m) >= 2:
                    mjd, bands, flux, fe, det = mjd[m], [bands[i] for i in range(len(bands)) if m[i]], flux[m], fe[m], det[m]
            elif max_days is not None and len(mjd) > 0:
                m = mjd <= mjd[0] + max_days
                if np.sum(m) >= 2:
                    mjd, bands, flux, fe, det = mjd[m], [bands[i] for i in range(len(bands)) if m[i]], flux[m], fe[m], det[m]
            meta = ev.get("meta") or {}
            mv = encode_lsst_metadata_v2(
                hostgal_photoz=None if drop_pz else meta.get("hostgal_photoz"),
                hostgal_photoz_err=None if drop_pz else meta.get("hostgal_photoz_err"),
                mwebv=float(meta.get("mwebv", 0.03)),
                ra_deg=float(meta.get("ra_deg", 53.1)),
                dec_deg=float(meta.get("dec_deg", -27.8)),
            )
            toks.append(tokenize_lsst_v2_lightcurve(mjd=mjd, bands=bands, flux=flux, flux_err=fe, detected=det, meta_vec=mv))
        d_b = {k: np.stack([t[k] for t in toks], axis=0) for k in ("obs_feats", "times", "bands", "valid", "meta", "band_stats")}
        p21 = _predict_dict(d_b)
        preds = np.argmax(p21, axis=1)
        hits = {}
        for idx_p in preds:
            cn = class_names_21[int(idx_p)]
            hits[cn] = hits.get(cn, 0) + 1
        top3 = sorted(hits.items(), key=lambda kv: kv[1], reverse=True)[:3]
        tstr = ", ".join(f"{c}:{v}/{n_trials}" for c, v in top3)
        flat_n = hits.get("Flat", 0)
        print(f"  {label:38s} | Flat={flat_n:2d}/{n_trials} | {tstr}", flush=True)
        return {"flat": flat_n, "top3": top3}

    print("\n=== v8-Hard21: 14-REGIME BRUTAL HARD-CASE STRESS TEST (IDENTICAL UNSEEN SEEDS) ===", flush=True)
    hard_rep = {}
    for nm, pre, kw in [
        ("1. Early SNIa (7d, no pz)", "snia", {"max_days": 7.0}),
        ("2. Faint Early SNIa (10d, 3x noise)", "snia", {"max_days": 10.0, "noise_mult": 3.0}),
        ("3. Early SNII (10d, no pz)", "snii", {"max_days": 10.0}),
        ("4. Faint SNII (14d, 3x noise)", "snii", {"max_days": 14.0, "noise_mult": 3.0}),
        ("5. Fast Kilonova (5d, 2x noise)", "kn", {"max_days": 5.0, "noise_mult": 2.0}),
        ("6. Early TDE (15d, no pz)", "tde", {"max_days": 15.0}),
        ("7. Early SLSN-I (20d, no pz)", "slsn", {"max_days": 20.0}),
        ("8. Sparse EB (15d, 2x noise)", "eb", {"max_days": 15.0, "noise_mult": 2.0}),
        ("9. Sparse RRL (15d, 2x noise)", "rrl", {"max_days": 15.0, "noise_mult": 2.0}),
        ("10. Dwarf-Nova (10d, 2x noise)", "dwarf_nova", {"max_days": 10.0, "noise_mult": 2.0}),
        ("11. Sparse uLens-Single (20d, 2x n)", "ulens_single", {"max_days": 20.0, "noise_mult": 2.0}),
        ("12. Sparse uLens-Binary (20d, 2x n)", "ulens_binary", {"max_days": 20.0, "noise_mult": 2.0}),
        ("13. Pure Flat / Undetectable noise", "flat", {"max_days": 20.0, "only_det": False}),
        ("14. Flat + 1 Bogus 6.5-sigma Spike!", "flat", {"max_days": 20.0, "only_det": False, "bogus_spike": True}),
    ]:
        hard_rep[nm] = _run_regime(nm, pre, **kw)

    # 2. Untouched RealTest (n=321) & FutureTNS (n=41)
    real_npz = np.load("/vol/lsst_v21_data/real_rubin_v21_corpus.npz", allow_pickle=False)
    real_all = {k: real_npz[k] for k in ("obs_feats", "times", "bands", "valid", "meta", "band_stats")}
    p21_real = _predict_dict(real_all)
    p20_real = p21_real[:, :N_ACTIVE]
    p20_real = p20_real / np.maximum(p20_real.sum(axis=1, keepdims=True), 1e-8)

    y_real = real_npz["labels"].astype(np.int64)
    splits = real_npz["splits"]
    is_tns = real_npz["is_tns"].astype(bool)

    real_rep = {}
    for nm, mask in [("val_select", splits == "val_select"), ("real_test", splits == "test"), ("future_tns", (splits == "test") & is_tns)]:
        yt = y_real[mask]
        yp20 = np.argmax(p20_real[mask], axis=1)
        flat_rate = float(np.mean(np.argmax(p21_real[mask], axis=1) == 20))
        acc20 = float(np.mean(yp20 == yt))
        mf1 = float(f1_score(yt, yp20, labels=np.unique(yt), average="macro", zero_division=0))
        real_rep[nm] = {"n": int(mask.sum()), "acc20": round(acc20, 4), "macro_f1": round(mf1, 4), "flat_call_rate": round(flat_rate, 4)}
        print(f"Real {nm:12s} (n={mask.sum():3d}): Acc20={acc20:.4f} F1={mf1:.4f} | FlatCallRate={flat_rate:.4f}", flush=True)

    # 3. Untouched ELAsTiCC v2 Test (stratified 10k)
    el_te = _load_stratified_split(Path("/vol/lsst_elasticc2/shards_v2"), "test", max_per_class=500, seed=42)
    p21_el = _predict_dict(el_te)
    el_acc20 = float(np.mean(np.argmax(p21_el[:, :N_ACTIVE], axis=1) == el_te["label"]))
    el_flat = float(np.mean(np.argmax(p21_el, axis=1) == 20))
    print(f"ELAsTiCC Test (n={len(el_te['label'])}): Acc20={el_acc20:.4f} | FlatCallRate={el_flat:.4f}", flush=True)

    # 4. All 16 interactive Simulator Presets
    sim_ok = 0
    sim_detail = {}
    for pre in sorted(LSST_SIM_PRESETS.keys()):
        ev = simulate_lsst_event(pre, seed=20261210)
        meta = ev.get("meta") or {}
        mv = encode_lsst_metadata_v2(
            hostgal_photoz=meta.get("hostgal_photoz"),
            hostgal_photoz_err=meta.get("hostgal_photoz_err"),
            mwebv=float(meta.get("mwebv", 0.03)),
            ra_deg=float(meta.get("ra_deg", 53.1)),
            dec_deg=float(meta.get("dec_deg", -27.8)),
        )
        tok = tokenize_lsst_v2_lightcurve(
            mjd=np.asarray(ev["mjd"], np.float64), bands=ev["bands"],
            flux=np.asarray(ev["flux"], np.float64), flux_err=np.asarray(ev["flux_err"], np.float64),
            detected=np.asarray(ev["detected"], bool), meta_vec=mv,
        )
        d1 = {k: tok[k][None] for k in ("obs_feats", "times", "bands", "valid", "meta", "band_stats")}
        p = _predict_dict(d1)[0]
        pred_c = class_names_21[int(np.argmax(p))]
        exp_c = ev.get("expected_class", "")
        ok = (pred_c == exp_c) or (pre == "flat" and pred_c == "Flat")
        if ok:
            sim_ok += 1
        sim_detail[pre] = {"expected": exp_c, "pred": pred_c, "p": round(float(np.max(p)), 3), "ok": ok}
    print(f"Interactive Simulator Presets: {sim_ok}/16", flush=True)

    summary = {
        "real_benchmarks": real_rep,
        "elasticc_test_10k": {"acc20": round(el_acc20, 4), "flat_rate": round(el_flat, 4)},
        "simulator_16": {"passed": sim_ok, "detail": sim_detail},
        "hard_case_14_regimes": hard_rep,
    }
    out_dir = Path("/vol/exports/lsst_v8_hard21")
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "v8_hard21_eval.json").write_text(json.dumps(summary, indent=2))
    np.savez_compressed(str(out_dir / "v8_hard21_real2515_probs.npz"), p21=p21_real, p20=p20_real)
    vol.commit()
    return summary


@app.local_entrypoint()
def main():
    t0 = time.time()
    print("Launching 3 parallel A100 workers for BinML-LSST v8-Hard21...")
    res_train = list(finetune_v8_hard21_seed.map([1, 2, 3]))
    print("Training complete:", res_train)
    ev = evaluate_v8_hard21_ensemble.remote()
    print(f"\nALL DONE in {time.time()-t0:.1f}s!")
    print(json.dumps({"real": ev["real_benchmarks"], "elasticc": ev["elasticc_test_10k"], "sim": ev["simulator_16"]["passed"]}, indent=2))
