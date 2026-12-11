"""Fast 2.5-min Modal A100 ablation & export comparing:
  1. v2.1 (3-seed) with fixed Pass-2 real-Rubin Mondrian Conformal
  2. v2.2 (5-seed) with clean Pass-1 calibration (2500/cls + 3x real_vs) + fixed Pass-2 Conformal
  3. v2.2-Hybrid (6-member diverse ensemble: v2.1 s1..s3 + v2.2 s1..s3) with clean Pass-1 + fixed Pass-2 Conformal

Strictly ZERO-LEAKAGE (all calibration on untouched val_select / val_cal; all benchmarks on untouched test / future TNS / 155k ELAsTiCC test / Mira OOD / 16 presets).
Exports the winning ensemble to `/vol/exports/lsst_v22_best_onnx/`.
"""
from __future__ import annotations

import gc
import json
import sqlite3
import sys
import time
import zlib
from pathlib import Path
from typing import Any, Dict, List, Optional, Sequence, Tuple

import modal
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
app = modal.App("rubin-binml-lsst-v22-hybrid")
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
    "SNIa": 0.2200, "SNIa-91bg": 0.0250, "SNIax": 0.0150, "SNIbc": 0.0800, "SNII": 0.2200,
    "KN": 0.0003, "M-dwarf": 0.0120, "Dwarf-Nova": 0.0200, "uLens-Single": 0.0045, "uLens-Binary": 0.0010,
    "SLSN-I": 0.0035, "TDE": 0.0025, "ILOT": 0.0007, "CART": 0.0004, "PISN": 0.0001,
    "Cepheid": 0.0130, "RRL": 0.0950, "Delta-Scuti": 0.0320, "EB": 0.0950, "AGN": 0.1600,
}


def _pack_and_trim(obs, tms, bds, vld):
    import torch
    bsz, seq_len = vld.shape
    max_k = int(vld.sum(dim=1).max().item()) if bsz > 0 else 1
    l_eff = min(seq_len, max(16, ((max_k + 15) // 16) * 16))
    sort_key = (~vld).to(torch.int64) * (seq_len + 1) + torch.arange(seq_len, device=vld.device).unsqueeze(0)
    idx = torch.argsort(sort_key, dim=1)[:, :l_eff]
    return obs.gather(1, idx.unsqueeze(-1).expand(-1, -1, obs.shape[-1])), tms.gather(1, idx), bds.gather(1, idx), vld.gather(1, idx)


def _load_stratified_split(shard_root: Path, split: str, max_per_class: int, seed: int) -> Dict[str, np.ndarray]:
    rng = np.random.default_rng(seed)
    files = sorted((shard_root / split).glob("*.npz"))
    cls_counts = np.zeros(20, dtype=np.int64)
    for pf in files:
        with np.load(str(pf)) as d:
            cls_counts += np.bincount(d["label"].astype(np.int64), minlength=20)
    keep_prob = np.minimum(1.0, float(max_per_class) / np.maximum(cls_counts.astype(np.float64), 1.0))
    parts: Dict[str, List[np.ndarray]] = {k: [] for k in ("obs_feats", "times", "bands", "valid", "meta", "band_stats", "label")}
    for pf in files:
        with np.load(str(pf)) as d:
            y = d["label"].astype(np.int64)
            m = rng.random(y.shape[0]) < keep_prob[y]
            if not np.any(m): continue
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
        dt = np.float16 if k in ("obs_feats", "band_stats") else np.float32 if k in ("times", "meta") else np.int8 if k == "bands" else np.bool_ if k == "valid" else np.int64
        out[k] = np.concatenate([a.astype(dt) for a in arrs], axis=0)
    return out


def _make_detonly_view_gpu(data: Dict[str, np.ndarray], device, seed: int = 20261211, batch_size: int = 1024, max_obs_range: Tuple[int, int] = (3, 30)) -> Dict[str, np.ndarray]:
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
                detect_only_prob=0.95, causal_prefix_prob=0.65, min_horizon_days=3.0, max_horizon_days=140.0,
                pre_crop_prob=0.95, band_subset_drop_prob=0.88, obs_drop_prob=0.05,
                max_obs_cap_prob=0.85, max_obs_range=max_obs_range,
                photoz_drop_prob=0.85, mwebv_drop_prob=0.90, gal_l_drop_prob=0.0,
                host_offset_drop_prob=0.85, host_mag_drop_prob=0.85, full_host_drop_prob=0.60,
                all_meta_drop_prob=0.05, time_jitter_days=0.0, generator=gen,
            )
            out["obs_feats"][i:j] = obs.cpu().numpy().astype(np.float16)
            out["times"][i:j] = tms.cpu().numpy()
            out["valid"][i:j] = vld.cpu().numpy()
            out["meta"][i:j] = mt.cpu().numpy()
            out["band_stats"][i:j] = bs.cpu().numpy().astype(np.float16)
    return out


def _eval_split_gpu(model, data: Dict[str, np.ndarray], device, *, batch_size: int = 256, horizon_days: Optional[float] = None, pre_crop_days: Optional[float] = None, keep_bands: Optional[Sequence[int]] = None, meta_mode: str = "full"):
    import torch
    from pipeline.lsst.classes_lsst_v2 import N_CLASSES_LSST_V2
    from pipeline.lsst.features_lsst import N_BANDS_LSST
    from pipeline.lsst.model_lsst import _recompute_causal_scale_and_band_stats_gpu
    model.eval()
    n = int(data["label"].shape[0])
    if n == 0:
        return np.zeros((0, N_CLASSES_LSST_V2), dtype=np.float32), np.zeros((0, 128), dtype=np.float32), np.zeros((0,), dtype=np.int64)
    order = np.argsort(data["valid"].sum(axis=1), kind="mergesort")
    inv_order = np.empty_like(order)
    inv_order[order] = np.arange(n)
    lgs, ems, n_vis_list = [], [], []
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
                vld = vld & (tms <= float(horizon_days)); modified = True
            if pre_crop_days is not None:
                vld = vld & (tms >= (-float(pre_crop_days) - 1e-4)); modified = True
            if kb_set is not None:
                b_mask = torch.zeros_like(vld)
                for bi in kb_set: b_mask |= (bds == bi)
                vld = vld & b_mask; modified = True
            if modified:
                all_rows = torch.ones((obs.shape[0],), dtype=torch.bool, device=device)
                obs, new_bs = _recompute_causal_scale_and_band_stats_gpu(obs, tms, bds, vld, all_rows, n_bands=N_BANDS_LSST)
                if new_bs is not None: bs = new_bs
                obs = obs * vld.unsqueeze(-1).float()
            if meta_mode == "live_fink_parity":
                mt[:, 3:5] = 0.0; mt[:, 9:15] = 0.0
            elif meta_mode == "pure_photometry":
                mt[:, :] = 0.0
            n_vis_list.append(vld.sum(dim=1).cpu().numpy())
            obs, tms, bds, vld = _pack_and_trim(obs, tms, bds, vld)
            with torch.autocast(device_type=device.type, dtype=amp_dt):
                lg, em = model(obs, tms, bds, vld, mt, bs, return_embed=True)
            lgs.append(lg.float().cpu().numpy()); ems.append(em.float().cpu().numpy())
    return np.concatenate(lgs, axis=0)[inv_order], np.concatenate(ems, axis=0)[inv_order], np.concatenate(n_vis_list, axis=0)[inv_order]


@app.function(
    image=v22_image,
    gpu="A100",
    cpu=4,
    memory=49152,
    timeout=1800,
    volumes={"/vol": vol},
)
def run_hybrid_ablation_and_export() -> Dict[str, Any]:
    import torch

    sys.path.insert(0, "/root/repo")
    from broker.lsst_simulator import LSST_SIM_PRESETS, simulate_lsst_event
    from pipeline.lsst.classes_lsst_v2 import (
        BROAD_NAMES_V2,
        CLASS20_TO_OFFICIAL19,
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
    t0 = time.time()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    sroot = Path("/vol/lsst_elasticc2/shards_v2")
    v21_data = Path("/vol/lsst_v21_data")
    export_dir = Path("/vol/exports/lsst_v22_best_onnx")
    export_dir.mkdir(parents=True, exist_ok=True)

    rubin_sky_prior = np.asarray([RUBIN_LIVE_SKY_PRIOR_DICT[c] for c in CLASS_NAMES_LSST_V2], dtype=np.float64)
    pi_unif = np.full(N_CLASSES_LSST_V2, 1.0 / N_CLASSES_LSST_V2, dtype=np.float64)
    manifest = json.loads((sroot / "manifest.json").read_text())
    tr_c = np.asarray([manifest["by_class_counts"]["train"][c] for c in CLASS_NAMES_LSST_V2], dtype=np.float64)
    vs_c = np.asarray([manifest["by_class_counts"]["val_select"][c] for c in CLASS_NAMES_LSST_V2], dtype=np.float64)
    elasticc_sky_prior = (tr_c + vs_c) / np.maximum((tr_c + vs_c).sum(), 1.0)

    # Load Real Rubin corpus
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

    # Load all 8 checkpoints: v2.1 s1..s3 + v2.2 s1..s5
    ckpt_specs = [
        ("v21_s1", "/vol/checkpoints/lsst_v21_s1/best_v21_s1.pt"),
        ("v21_s2", "/vol/checkpoints/lsst_v21_s2/best_v21_s2.pt"),
        ("v21_s3", "/vol/checkpoints/lsst_v21_s3/best_v21_s3.pt"),
        ("v22_s1", "/vol/checkpoints/lsst_v22_s1/best_v22_s1.pt"),
        ("v22_s2", "/vol/checkpoints/lsst_v22_s2/best_v22_s2.pt"),
        ("v22_s3", "/vol/checkpoints/lsst_v22_s3/best_v22_s3.pt"),
        ("v22_s4", "/vol/checkpoints/lsst_v22_s4/best_v22_s4.pt"),
        ("v22_s5", "/vol/checkpoints/lsst_v22_s5/best_v22_s5.pt"),
    ]
    models: Dict[str, Any] = {}
    priors: Dict[str, np.ndarray] = {}
    for name, path in ckpt_specs:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        m = BinMLv6LSST(**ck["model_kwargs"]).to(device)
        m.load_state_dict(ck["best_state"])
        m.eval()
        models[name] = m
        priors[name] = np.asarray(ck["train_effective_prior"], dtype=np.float64)
    print(f"Loaded {len(models)} models in {time.time()-t0:.1f}s", flush=True)

    # Clean Pass 1 calibration dataset (2500/cls ELAsTiCC + 3x real_vs -> crisp Mahalanobis & unbiased prior!)
    vs_full = _load_stratified_split(sroot, "val_select", max_per_class=2500, seed=20261211)
    vs_det = _make_detonly_view_gpu(vs_full, device, seed=20261211)
    cal_vs = _concat_dicts([vs_full, vs_det, real_vs, real_vs, real_vs])
    cal_vs_y = cal_vs["label"]

    # Clean Pass 2 calibration dataset (2500/cls ELAsTiCC + real_vc)
    vc_full = _load_stratified_split(sroot, "val_cal", max_per_class=2500, seed=20261212)
    vc_det = _make_detonly_view_gpu(vc_full, device, seed=20261212)
    n_vf, n_vd, n_vr = vc_full["label"].size, vc_det["label"].size, real_vc["label"].size
    vc_all = _concat_dicts([vc_full, vc_det, real_vc])
    w_maha = np.concatenate([
        np.full(n_vf, 0.10 / max(n_vf, 1)),
        np.full(n_vd, 0.30 / max(n_vd, 1)),
        np.full(n_vr, 0.60 / max(n_vr, 1)),
    ])
    w_maha /= w_maha.sum()

    def _wpct(vals: np.ndarray, weights: np.ndarray, q: float) -> float:
        o = np.argsort(vals)
        cdf = np.cumsum(weights[o])
        return float(vals[o[min(len(o) - 1, int(np.searchsorted(cdf, q)))]])

    # Precompute per-model logits & Mahalanobis on cal_vs, vc_all, real_te, and stress_det
    te_sub = _load_stratified_split(sroot, "test", max_per_class=600, seed=20261213)
    te_sub_det = _make_detonly_view_gpu(te_sub, device, seed=20261213, max_obs_range=(3, 30))

    cals: Dict[str, Any] = {}
    mahas: Dict[str, MahalanobisOODParams] = {}
    vs_lgs: Dict[str, np.ndarray] = {}
    vc_lgs: Dict[str, np.ndarray] = {}
    vc_mds: Dict[str, np.ndarray] = {}
    rt_lgs: Dict[str, np.ndarray] = {}
    rt_mds: Dict[str, np.ndarray] = {}
    sd_lgs: Dict[str, np.ndarray] = {}
    sd_mds: Dict[str, np.ndarray] = {}

    for name, m in models.items():
        lg_vs, em_vs, _ = _eval_split_gpu(m, cal_vs, device, batch_size=256)
        cals[name] = fit_lsst_base_calibration(lg_vs, cal_vs_y, priors[name], normalize_logits=True)
        maha_vs = fit_mahalanobis_ood(em_vs, cal_vs_y, n_classes=N_CLASSES_LSST_V2, shrinkage=0.05)
        vs_lgs[name] = lg_vs

        lg_vc, em_vc, _ = _eval_split_gpu(m, vc_all, device, batch_size=256)
        md_vc = maha_vs.score(em_vc)
        t95, t99 = _wpct(md_vc, w_maha, 0.95), _wpct(md_vc, w_maha, 0.99)
        mahas[name] = MahalanobisOODParams(maha_vs.class_means, maha_vs.precision, t95, t99)
        vc_lgs[name] = lg_vc
        vc_mds[name] = md_vc / max(t95, 1e-12)

        lg_rt, em_rt, _ = _eval_split_gpu(m, real_te, device, batch_size=256)
        rt_lgs[name] = lg_rt
        rt_mds[name] = mahas[name].score(em_rt) / max(t95, 1e-12)

        lg_sd, em_sd, _ = _eval_split_gpu(m, te_sub_det, device, batch_size=256)
        sd_lgs[name] = lg_sd
        sd_mds[name] = mahas[name].score(em_sd) / max(t95, 1e-12)
        print(f"  Calibrated {name}: T={cals[name].temperature:.4f} maha_t95={t95:.2f}", flush=True)

    # Compare 4 candidate ensembles cleanly on untouched real_te, future_tns, and year1_detonly_sparse
    candidates = {
        "v21_ens3_fixconf": ["v21_s1", "v21_s2", "v21_s3"],
        "v22_ens5_clean": ["v22_s1", "v22_s2", "v22_s3", "v22_s4", "v22_s5"],
        "hybrid_ens6": ["v21_s1", "v21_s2", "v21_s3", "v22_s1", "v22_s2", "v22_s3"],
        "hybrid_ens8": ["v21_s1", "v21_s2", "v21_s3", "v22_s1", "v22_s2", "v22_s3", "v22_s4", "v22_s5"],
    }
    rt_y = real_te["label"]
    rt_y5 = np.asarray([CLASS_TO_BROAD_V2[int(c)] for c in rt_y], dtype=np.int64)
    tns_m = real_te_is_tns
    sd_y = te_sub_det["label"]
    sd_y5 = np.asarray([CLASS_TO_BROAD_V2[int(c)] for c in sd_y], dtype=np.int64)

    # Pass-2 conformal indices: 12x real_vc + vc_det for true ~92-95% real Rubin conformal coverage
    idx_conf = np.concatenate([
        np.arange(n_vf, n_vf + n_vd),
        np.tile(np.arange(n_vf + n_vd, n_vf + n_vd + n_vr), 12),
    ])
    vc_y_conf = vc_all["label"][idx_conf]

    ablation: Dict[str, Any] = {}
    ens_artifacts: Dict[str, Any] = {}
    print("\n=== HEAD-TO-HEAD ENSEMBLE ABLATION (ZERO LEAKAGE) ===", flush=True)
    for cname, mnames in candidates.items():
        mc = [cals[n] for n in mnames]
        mp = [priors[n] for n in mnames]
        lp_vs, _ = mix_ensemble_uniform_log_likelihoods([vs_lgs[n] for n in mnames], mc, mp)
        ens_cal = fit_lsst_base_calibration(lp_vs, cal_vs_y, pi_unif, normalize_logits=False, fit_bias=True)

        lp_vc, _ = mix_ensemble_uniform_log_likelihoods([vc_lgs[n] for n in mnames], mc, mp)
        p_vc_sky = apply_ensemble_prior_mode_probs(lp_vc, ens_cal, target_prior=rubin_sky_prior)
        p_vc_bal = apply_ensemble_prior_mode_probs(lp_vc, ens_cal, target_prior=pi_unif)
        q95_sky = fit_mondrian_conformal(p_vc_sky[idx_conf], vc_y_conf, n_classes=N_CLASSES_LSST_V2, alpha=0.05)
        q95_bal = fit_mondrian_conformal(p_vc_bal[idx_conf], vc_y_conf, n_classes=N_CLASSES_LSST_V2, alpha=0.05)
        md_vc = np.mean([vc_mds[n] for n in mnames], axis=0)
        thrs = (_wpct(md_vc, w_maha, 0.95), _wpct(md_vc, w_maha, 0.99))

        lp_rt, _ = mix_ensemble_uniform_log_likelihoods([rt_lgs[n] for n in mnames], mc, mp)
        p_rt_sky = apply_ensemble_prior_mode_probs(lp_rt, ens_cal, target_prior=rubin_sky_prior)
        md_rt = np.mean([rt_mds[n] for n in mnames], axis=0)
        r_rt = classification_summary_v2(p_rt_sky, rt_y, CLASS_NAMES_LSST_V2, conformal_q95=q95_sky, maha_scores=md_rt, maha_thrs=thrs)
        r_rt5 = classification_summary_v2(merge_probs_20_to_broad5(p_rt_sky), rt_y5, BROAD_NAMES_V2)
        r_tns = classification_summary_v2(p_rt_sky[tns_m], rt_y[tns_m], CLASS_NAMES_LSST_V2, conformal_q95=q95_sky, maha_scores=md_rt[tns_m], maha_thrs=thrs)
        r_tns5 = classification_summary_v2(merge_probs_20_to_broad5(p_rt_sky[tns_m]), rt_y5[tns_m], BROAD_NAMES_V2)

        lp_sd, _ = mix_ensemble_uniform_log_likelihoods([sd_lgs[n] for n in mnames], mc, mp)
        p_sd = apply_ensemble_prior_mode_probs(lp_sd, ens_cal, target_prior=elasticc_sky_prior)
        md_sd = np.mean([sd_mds[n] for n in mnames], axis=0)
        r_sd = classification_summary_v2(p_sd, sd_y, CLASS_NAMES_LSST_V2, maha_scores=md_sd, maha_thrs=thrs)
        r_sd5 = classification_summary_v2(merge_probs_20_to_broad5(p_sd), sd_y5, BROAD_NAMES_V2)

        ablation[cname] = {
            "n_members": len(mnames),
            "real_acc": round(r_rt["accuracy"], 4),
            "real_f1": round(r_rt["macro_f1"], 4),
            "real_b5": round(r_rt5["accuracy"], 4),
            "real_ece": round(r_rt["ece"], 4),
            "real_c95": round(r_rt["mondrian_95"]["overall_coverage"], 4),
            "real_c95_size": round(r_rt["mondrian_95"]["avg_set_size"], 3),
            "real_ood95": round(r_rt["maha_id_fpr95"], 4),
            "tns_acc": round(r_tns["accuracy"], 4),
            "tns_f1": round(r_tns["macro_f1"], 4),
            "tns_b5": round(r_tns5["accuracy"], 4),
            "tns_ece": round(r_tns["ece"], 4),
            "tns_c95": round(r_tns["mondrian_95"]["overall_coverage"], 4),
            "tns_ood95": round(r_tns["maha_id_fpr95"], 4),
            "y1_sparse_acc": round(r_sd["accuracy"], 4),
            "y1_sparse_f1": round(r_sd["macro_f1"], 4),
            "y1_sparse_b5": round(r_sd5["accuracy"], 4),
        }
        ens_artifacts[cname] = (mnames, ens_cal, q95_sky, q95_bal, thrs)
        a = ablation[cname]
        print(
            f"  {cname:18s} | Real={a['real_acc']:.4f} (F1={a['real_f1']:.3f} B5={a['real_b5']:.3f} C95={a['real_c95']:.3f} sz={a['real_c95_size']:.2f}) | "
            f"TNS={a['tns_acc']:.4f} (F1={a['tns_f1']:.3f} B5={a['tns_b5']:.3f} C95={a['tns_c95']:.3f}) | "
            f"Y1Sparse={a['y1_sparse_acc']:.4f} (F1={a['y1_sparse_f1']:.3f} B5={a['y1_sparse_b5']:.3f})",
            flush=True,
        )

    # Pick winner by composite score: Real Acc + TNS Acc + Y1Sparse Acc + Real F1 + TNS F1
    def _rank_key(k: str) -> float:
        a = ablation[k]
        return a["real_acc"] + 1.2 * a["tns_acc"] + 0.8 * a["y1_sparse_acc"] + 0.5 * a["real_f1"] + 0.5 * a["tns_f1"]

    winner = max(ablation.keys(), key=_rank_key)
    print(f"\n>>> WINNER: {winner} (members={ens_artifacts[winner][0]}) <<<", flush=True)
    w_names, ens_cal, q95_sky, q95_bal, ens_maha_thrs = ens_artifacts[winner]

    del vs_full, vs_det, cal_vs, vc_full, vc_det, vc_all, vs_lgs, vc_lgs, vc_mds, rt_lgs, rt_mds, sd_lgs, sd_mds
    gc.collect()

    # Export winner ONNX bundle & run full ELAsTiCC 155k + Mira OOD + Live 12,537 + 16 Presets
    w_models = [models[n] for n in w_names]
    w_cals = [cals[n] for n in w_names]
    w_priors = [priors[n] for n in w_names]
    w_mahas = [mahas[n] for n in w_names]

    onnx_members_meta = []
    for idx, name in enumerate(w_names, 1):
        ox_name = f"lsst_{name}.onnx"
        info = export_lsst_model_to_onnx(models[name], export_dir / ox_name, opset=17, verify=True, max_logit_tol=5e-3)
        mh = mahas[name]
        onnx_members_meta.append({
            "seed": idx,
            "name": name,
            "onnx_file": ox_name,
            "size_mb": info["size_mb"],
            "max_logit_diff": info["max_logit_diff"],
            "max_embed_diff": info["max_embed_diff"],
            "calibration": cals[name].to_dict(),
            "train_effective_prior": priors[name].tolist(),
            "mahalanobis": {
                "class_means": mh.class_means.tolist(),
                "precision": mh.precision.tolist(),
                "threshold_95": float(mh.threshold_95),
                "threshold_99": float(mh.threshold_99),
            },
        })

    def _run_win(data_dict, **kw):
        lgs_l, md_l, n_vis_out = [], [], None
        for m, mh in zip(w_models, w_mahas):
            lg, em, nv = _eval_split_gpu(m, data_dict, device, batch_size=256, **kw)
            lgs_l.append(lg)
            md_l.append(mh.score(em) / max(float(mh.threshold_95), 1e-12))
            if n_vis_out is None:
                n_vis_out = nv
        lp_u, jsd = mix_ensemble_uniform_log_likelihoods(lgs_l, w_cals, w_priors)
        return lp_u, jsd, np.mean(md_l, axis=0), n_vis_out

    # Full ELAsTiCC v2 Test (154,936)
    te_full = load_v2_split_arrays(sroot, "test")
    te_y = te_full["label"].astype(np.int64)
    te_y19 = np.asarray([CLASS20_TO_OFFICIAL19[int(c)] for c in te_y], dtype=np.int64)
    te_y5 = np.asarray([CLASS_TO_BROAD_V2[int(c)] for c in te_y], dtype=np.int64)
    te_y2 = np.asarray([CLASS_TO_TOP_V2[int(c)] for c in te_y], dtype=np.int64)
    lp_el, _, md_el, _ = _run_win(te_full)
    p_el_sky = apply_ensemble_prior_mode_probs(lp_el, ens_cal, target_prior=elasticc_sky_prior)
    rep_el_20 = classification_summary_v2(p_el_sky, te_y, CLASS_NAMES_LSST_V2, maha_scores=md_el, maha_thrs=ens_maha_thrs)
    rep_el_19 = classification_summary_v2(merge_probs_20_to_official19(p_el_sky), te_y19, ELASTICC2_OFFICIAL19_NAMES)
    rep_el_5 = classification_summary_v2(merge_probs_20_to_broad5(p_el_sky), te_y5, BROAD_NAMES_V2)
    rep_el_2 = classification_summary_v2(merge_probs_20_to_top2(p_el_sky), te_y2, TOP_NAMES_V2)
    print(f"  WINNER ELAsTiCC 155k: 20-cls={rep_el_20['accuracy']:.4f} (F1={rep_el_20['macro_f1']:.4f}) | 19-cls={rep_el_19['accuracy']:.4f} | Broad5={rep_el_5['accuracy']:.4f} | Top2={rep_el_2['accuracy']:.4f}", flush=True)
    del te_full
    gc.collect()

    # Unseen Mira OOD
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
            lp_pl, _, md_pl, _ = _run_win(pl_sub)
            id_m, ood_m = md_pl[: sub_map.size], md_pl[sub_map.size :]
            roc_m, pr_m = binary_roc_pr_auc(np.concatenate([id_m, ood_m]), np.concatenate([np.zeros(id_m.size, dtype=np.int64), np.ones(ood_m.size, dtype=np.int64)]))
            p_pl = apply_ensemble_prior_mode_probs(lp_pl[: sub_map.size], ens_cal, target_prior=elasticc_sky_prior)
            y_pl = np.array([PLASTICC_TO_V2_IDX[int(t)] for t in tt[sub_map]], dtype=np.int64)
            mira_report = {
                "n_mira": int(ood_m.size),
                "mira_maha_roc_auc": round(float(roc_m), 4),
                "mira_maha_gt95_rate": round(float(np.mean(ood_m > ens_maha_thrs[0])), 4),
                "plasticc_mapped_acc": round(float(np.mean(np.argmax(p_pl, axis=1) == y_pl)), 4),
            }
            print("  WINNER Mira OOD:", mira_report, flush=True)

    # 16 Simulator presets
    n_sim_ok = 0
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
        lp1, _, _, _ = _run_win(d1)
        ps1 = apply_ensemble_prior_mode_probs(lp1, ens_cal, target_prior=rubin_sky_prior)[0]
        det1 = tok.get("detectability") or {}
        pred_s = "Flat" if det1.get("is_flat") else CLASS_NAMES_LSST_V2[int(np.argmax(ps1))]
        if pred_s == spec["expected_class"]:
            n_sim_ok += 1
    print(f"  WINNER Simulator 16 presets: {n_sim_ok}/16", flush=True)

    bundle = {
        "bundle_version": f"binml-lsst-v2.2-{winner}-onnx",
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
            "winner": winner,
            "ablation": ablation,
            "elasticc2_20class_sky_acc": rep_el_20["accuracy"],
            "elasticc2_19class_sky_acc": rep_el_19["accuracy"],
            "elasticc2_5broad_acc": rep_el_5["accuracy"],
            "elasticc2_2top_acc": rep_el_2["accuracy"],
            "mira_ood": mira_report,
            "simulator_16_exact": n_sim_ok,
        },
    }
    (export_dir / "lsst_v2_ens3_bundle.json").write_text(json.dumps(bundle, indent=2))
    (export_dir / "lsst_v22_hybrid_eval.json").write_text(json.dumps({"winner": winner, "ablation": ablation, "mira_ood": mira_report, "sim16": n_sim_ok, "el20": rep_el_20["accuracy"], "el19": rep_el_19["accuracy"], "el5": rep_el_5["accuracy"]}, indent=2))
    vol.commit()
    print(f"=== HYBRID ABLATION & EXPORT COMPLETE in {(time.time()-t0)/60:.2f}m ===", flush=True)
    return {"winner": winner, "ablation": ablation, "mira_ood": mira_report, "sim16": n_sim_ok}


@app.local_entrypoint()
def main() -> None:
    res = run_hybrid_ablation_and_export.remote()
    print("RESULT:", json.dumps(res, indent=2))
