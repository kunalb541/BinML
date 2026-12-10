"""Zero-leakage scientific diagnostics & external zero-shot transfer suite for BinML-LSST.

Evaluates a calibrated (1..M)-seed `BinMLv6LSST` ensemble (using the saved `*_cal.json` from
`deploy/modal_train_lsst.py --eval-ensemble`) across FOUR rigorous scientific benchmarks:

  1. **Causal Early-Alert Horizon Sweep** (`+3 d`, `+7 d`, `+14 d`, `+30 d`, `+60 d`, `Full`) on
     strictly untouched pure-`lincc` `Test` (`72,086` objects) — truncating `times <= H` and
     recomputing `ch1`, `ch5` (`dt_any`), `ch6` (`dt_same`), `ch7` (`slope_same`), and all `30`
     `band_stats` strictly on visible tokens (zero future leakage!).
  2. **Host-Photo-z & Sky-Context Ablations** (`No-Photo-z` `meta[:, :4]=0` & `Pure-Photometry`
     `meta[:]=0`) on untouched `Test` — quantifying hostless/blind alert performance.
  3. **Zero-Shot External Transfer #1 — ELAsTiCC v2 (`ErneVizcaino/elasticc2-periodic-variables`):**
     Rubin's newer SNANA 6-band `ugrizy` simulation (`EB`, `RRL` in-taxonomy + unseen OOD `Cepheid`
     & `Delta Scuti`!), streamed on Modal's 10 Gbps network (`PHOTFLAG & 4096 != 0` detections).
  4. **Zero-Shot External Transfer #2 — `Zenodo-ML/LSST-Light-Curves-Microlensing` (`rubin-sim`):**
     Independent single-band Galactic Microlensing simulator (`MicroLIA_ML`, `MicroLIA_RRLyrae`,
     unseen `Binary_ML`, `Boson_Stars`, `NFW`) via exact FLUXCAL ZP=27.5 (`gen_baseline`).
"""
from __future__ import annotations

import json
import math
from pathlib import Path
import sys
import time
from typing import Any, Dict, List, Optional, Sequence, Tuple

import modal
import numpy as np

REPO_ROOT = Path(__file__).resolve().parents[1]
app = modal.App("rubin-binml-lsst-diag-v1")
vol = modal.Volume.from_name("roman-binml-v2-vol", create_if_missing=True)

diag_image = (
    modal.Image.debian_slim(python_version="3.11")
    .pip_install(
        "torch>=2.3",
        "numpy>=1.26",
        "scipy>=1.12",
        "pyarrow>=15",
        "pandas>=2.2",
        "httpx>=0.27",
    )
    .add_local_dir(str(REPO_ROOT / "pipeline"), remote_path="/root/repo/pipeline")
)


def _download_cached(url: str, dest: Path, max_attempts: int = 6) -> Path:
    import random
    import httpx

    if dest.is_file() and dest.stat().st_size > 0:
        return dest
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_suffix(dest.suffix + ".part")
    for attempt in range(max_attempts):
        try:
            with httpx.stream("GET", url, timeout=600.0, follow_redirects=True) as r:
                if r.status_code == 429 and attempt < max_attempts - 1:
                    ra = float(r.headers.get("Retry-After", 5 * (2 ** attempt)))
                    time.sleep(min(ra, 60.0) + random.uniform(0.5, 2.5))
                    continue
                r.raise_for_status()
                with open(tmp, "wb") as f:
                    for ch in r.iter_bytes(4 * 1024 * 1024):
                        f.write(ch)
            tmp.replace(dest)
            return dest
        except Exception:
            tmp.unlink(missing_ok=True)
            if attempt == max_attempts - 1:
                raise
            time.sleep(min(4 * (2 ** attempt), 60.0) + random.uniform(0.5, 2.0))
    return dest


def _load_ensemble_bundle(ckpt_paths: List[str], cal_json_path: str, device: Any) -> Dict[str, Any]:
    import torch
    from pipeline.lsst.model_lsst import BinMLv6LSST
    from pipeline.v2.calibrate import MahalanobisOODParams, TempBiasCalibration

    cal_doc = json.loads(Path(cal_json_path).read_text())
    ec = cal_doc["ens_calibration"]
    ens_cal = TempBiasCalibration(
        temperature=float(ec["temperature"]),
        prior_bias=np.asarray(ec["prior_bias"], dtype=np.float64),
        nll_before=float(ec["nll_before"]),
        nll_after=float(ec["nll_after"]),
        ece_before=float(ec["ece_before"]),
        ece_after=float(ec["ece_after"]),
        normalize_logits=bool(ec.get("normalize_logits", False)),
    )

    members = []
    member_cals = []
    member_priors = []
    for p in ckpt_paths:
        ck = torch.load(p, map_location="cpu", weights_only=False)
        model = BinMLv6LSST(**ck["model_kwargs"]).to(device)
        model.load_state_dict(ck["model_state"])
        model.eval()
        cd = ck["calibration"]
        cal = TempBiasCalibration(
            temperature=float(cd["temperature"]),
            prior_bias=np.asarray(cd["prior_bias"], dtype=np.float64),
            nll_before=float(cd["nll_before"]),
            nll_after=float(cd["nll_after"]),
            ece_before=float(cd["ece_before"]),
            ece_after=float(cd["ece_after"]),
            normalize_logits=bool(cd.get("normalize_logits", True)),
        )
        md = ck["mahalanobis"]
        maha = MahalanobisOODParams(
            class_means=np.asarray(md["class_means"], dtype=np.float64),
            precision=np.asarray(md["precision"], dtype=np.float64),
            threshold_95=float(md["threshold_95"]),
            threshold_99=float(md["threshold_99"]),
        )
        members.append((model, maha))
        member_cals.append(cal)
        member_priors.append(np.asarray(ck["train_effective_prior"], dtype=np.float64))

    return {
        "members": members,
        "member_cals": member_cals,
        "member_priors": member_priors,
        "ens_cal": ens_cal,
        "plasticc_prior": np.asarray(cal_doc["plasticc_prior"], dtype=np.float64),
        "sky_prior": np.asarray(cal_doc["sky_prior"], dtype=np.float64),
        "ens_maha_thrs": tuple(float(x) for x in cal_doc["ens_maha_thresholds"]),
        "q95_pl": np.asarray(cal_doc["conformal_q95_plasticc"], dtype=np.float64),
        "q95_sky": np.asarray(cal_doc["conformal_q95_sky"], dtype=np.float64),
    }


def _score_arrays_ensemble(
    bundle: Dict[str, Any],
    data: Dict[str, np.ndarray],
    device: Any,
    *,
    horizon_days: Optional[float] = None,
    zero_photoz: bool = False,
    zero_all_meta: bool = False,
    batch_size: int = 512,
) -> Dict[str, np.ndarray]:
    """Run all `M` ensemble members on tokenized arrays with optional causal prefix truncation or meta ablation."""
    import torch
    from pipeline.lsst.metrics_lsst import apply_ensemble_prior_mode_probs, mix_ensemble_uniform_log_likelihoods
    from pipeline.lsst.model_lsst import _recompute_causal_scale_and_band_stats_gpu

    n = int(data["obs_feats"].shape[0])
    m_cnt = len(bundle["members"])
    raw_per_m: List[List[np.ndarray]] = [[] for _ in range(m_cnt)]
    md_per_m: List[List[np.ndarray]] = [[] for _ in range(m_cnt)]
    n_vis_chunks: List[np.ndarray] = []

    with torch.no_grad():
        for i in range(0, n, batch_size):
            obs = torch.from_numpy(data["obs_feats"][i : i + batch_size]).to(device, dtype=torch.float32)
            tm = torch.from_numpy(data["times"][i : i + batch_size]).to(device, dtype=torch.float32)
            bd = torch.from_numpy(data["bands"][i : i + batch_size]).to(device, dtype=torch.long)
            vl = torch.from_numpy(data["valid"][i : i + batch_size]).to(device, dtype=torch.bool)
            mt = torch.from_numpy(data["meta"][i : i + batch_size]).to(device, dtype=torch.float32)
            bs_t = torch.from_numpy(data["band_stats"][i : i + batch_size]).to(device, dtype=torch.float32)

            if zero_all_meta:
                mt = torch.zeros_like(mt)
            elif zero_photoz:
                mt = mt.clone()
                mt[:, :4] = 0.0

            if horizon_days is not None:
                cand = vl & (tm <= float(horizon_days))
                changed = (cand != vl).any(dim=1)
                vl = cand
                if changed.any():
                    obs, new_bs = _recompute_causal_scale_and_band_stats_gpu(obs, tm, bd, vl, changed)
                    if new_bs is not None:
                        bs_t = bs_t.clone()
                        bs_t[changed] = new_bs.to(bs_t.dtype)
                obs = obs * vl.unsqueeze(-1).to(obs.dtype)

            n_vis_chunks.append(vl.sum(dim=1).cpu().numpy())
            for m_idx, (model, maha) in enumerate(bundle["members"]):
                with torch.amp.autocast("cuda", dtype=torch.bfloat16):
                    lg, em = model(obs, tm, bd, vl, mt, bs_t, return_embed=True)
                raw_per_m[m_idx].append(lg.float().cpu().numpy())
                em_np = em.float().cpu().numpy()
                md_per_m[m_idx].append(maha.score(em_np) / max(float(maha.threshold_95), 1e-12))

    raw_list = [np.concatenate(c, axis=0) for c in raw_per_m]
    md_ens = np.mean([np.concatenate(c, axis=0) for c in md_per_m], axis=0)
    lp_unif, jsd = mix_ensemble_uniform_log_likelihoods(raw_list, bundle["member_cals"], bundle["member_priors"])
    probs_pl = apply_ensemble_prior_mode_probs(lp_unif, bundle["ens_cal"], target_prior=bundle["plasticc_prior"])
    probs_sky = apply_ensemble_prior_mode_probs(lp_unif, bundle["ens_cal"], target_prior=bundle["sky_prior"])
    return {
        "probs_pl": probs_pl,
        "probs_sky": probs_sky,
        "maha": md_ens,
        "jsd": jsd,
        "n_vis": np.concatenate(n_vis_chunks, axis=0),
    }


@app.function(
    image=diag_image,
    gpu=["L40S", "A100-40GB", "A100-80GB", "A10G"],
    cpu=8,
    memory=49152,
    volumes={"/vol": vol},
    timeout=7200,
)
def run_lsst_diagnostics_on_vol(
    ckpt_paths: List[str],
    cal_json_path: str,
    shard_subdir: str = "lsst_plasticc/shards_v1",
    max_per_ext_class: int = 5000,
    only_external: bool = False,
) -> Dict[str, Any]:
    """Run all 4 scientific diagnostics & external zero-shot transfer benchmarks on Modal GPU."""
    import gc
    import pandas as pd
    import pyarrow.parquet as pq
    import torch

    vol.reload()
    sys.path.insert(0, "/root/repo")
    from pipeline.lsst.classes_lsst import CLASS_NAMES_LSST
    from pipeline.lsst.datasets_lsst import (
        ELASTICC2_BASE,
        ZENODO_LSST_ML_URL,
        load_lsst_shard,
        pack_lsst_records_to_shard,
        tokenize_plasticc_object,
        tokenize_zenodo_lsst_microlensing_row,
    )
    from pipeline.lsst.metrics_lsst import binary_roc_pr_auc, summarize_lsst_classification

    device = torch.device("cuda")
    torch.backends.cuda.matmul.allow_tf32 = True
    bundle = _load_ensemble_bundle(ckpt_paths, cal_json_path, device)
    m95_thr, m99_thr = bundle["ens_maha_thrs"]

    # ------------------------------------------------------------------
    # 1 & 2. Causal Early-Alert Horizon Sweep + Photo-z Ablations (Untouched Test)
    # ------------------------------------------------------------------
    horizon_results: Dict[str, Any] = {}
    ablation_results: Dict[str, Any] = {}
    if not only_external:
        te_files = sorted((Path("/vol") / shard_subdir / "test").glob("*.npz"))
        te_parts = [load_lsst_shard(f) for f in te_files]
        te = {k: np.concatenate([p[k] for p in te_parts], axis=0) for k in te_parts[0]}
        del te_parts
        ml = te["is_lincc"].astype(bool) if "is_lincc" in te else np.ones(te["label"].shape, dtype=bool)
        te_lincc = {k: v[ml] for k, v in te.items()}

        horizons: List[Tuple[str, Optional[float]]] = [
            ("+3d", 3.0),
            ("+7d", 7.0),
            ("+14d", 14.0),
            ("+30d", 30.0),
            ("+60d", 60.0),
            ("full", None),
        ]
        for h_label, h_val in horizons:
            t0 = time.perf_counter()
            sc = _score_arrays_ensemble(bundle, te_lincc, device, horizon_days=h_val)
            has_obs = sc["n_vis"] >= 1
            sum_pl = summarize_lsst_classification(
                sc["probs_pl"][has_obs], te_lincc["label"][has_obs],
                ddf=te_lincc["ddf"][has_obs], conformal_q95=bundle["q95_pl"],
                maha_scores=sc["maha"][has_obs], maha_thrs=(m95_thr, m99_thr), jsd=sc["jsd"][has_obs],
            )
            sum_sky = summarize_lsst_classification(
                sc["probs_sky"][has_obs], te_lincc["label"][has_obs],
                ddf=te_lincc["ddf"][has_obs], conformal_q95=bundle["q95_sky"],
                maha_scores=sc["maha"][has_obs], maha_thrs=(m95_thr, m99_thr), jsd=sc["jsd"][has_obs],
            )
            sc_all_kn_mask = te["label"] == 9
            kn_info = {}
            if np.any(sc_all_kn_mask):
                te_kn = {k: v[sc_all_kn_mask] for k, v in te.items()}
                sc_kn = _score_arrays_ensemble(bundle, te_kn, device, horizon_days=h_val)
                kn_info = {
                    "n_kn": int(sc_all_kn_mask.sum()),
                    "median_vis_obs": float(np.median(sc_kn["n_vis"])),
                    "plasticc_top1_recall": round(float((sc_kn["probs_pl"].argmax(axis=1) == 9).mean()), 4),
                    "sky_top1_recall": round(float((sc_kn["probs_sky"].argmax(axis=1) == 9).mean()), 4),
                    "mean_p_kn_plasticc": round(float(sc_kn["probs_pl"][:, 9].mean()), 4),
                }
            horizon_results[h_label] = {
                "median_vis_obs": float(np.median(sc["n_vis"][has_obs])),
                "frac_with_obs": round(float(has_obs.mean()), 4),
                "plasticc_mode": {
                    "wll": sum_pl["plasticc_weighted_logloss"],
                    "accuracy": sum_pl["accuracy"],
                    "macro_f1": sum_pl["macro_f1"],
                    "galactic_f1": sum_pl["galactic_macro_f1"],
                    "extragalactic_f1": sum_pl["extragalactic_macro_f1"],
                    "ece": sum_pl["ece"],
                    "per_class_f1": {c: sum_pl["per_class"][c]["f1"] for c in CLASS_NAMES_LSST},
                },
                "sky_mode": {
                    "accuracy": sum_sky["accuracy"],
                    "macro_f1": sum_sky["macro_f1"],
                    "galactic_f1": sum_sky["galactic_macro_f1"],
                    "extragalactic_f1": sum_sky["extragalactic_macro_f1"],
                    "ece": sum_sky["ece"],
                    "per_class_f1": {c: sum_sky["per_class"][c]["f1"] for c in CLASS_NAMES_LSST},
                },
                "kn_pooled_test": kn_info,
            }
            print(
                f"[Diag Horizon {h_label:4s}] med_obs={horizon_results[h_label]['median_vis_obs']:.0f} | "
                f"PL WLL={sum_pl['plasticc_weighted_logloss']:.4f} | Sky Acc={sum_sky['accuracy']:.4f} "
                f"MacroF1={sum_sky['macro_f1']:.4f} ({time.perf_counter()-t0:.1f}s)",
                flush=True,
            )

        for ab_name, z_pz, z_all in [("no_photoz", True, False), ("pure_photometry_no_meta", True, True)]:
            sc = _score_arrays_ensemble(bundle, te_lincc, device, zero_photoz=z_pz, zero_all_meta=z_all)
            s_pl = summarize_lsst_classification(sc["probs_pl"], te_lincc["label"], ddf=te_lincc["ddf"], jsd=sc["jsd"])
            s_sky = summarize_lsst_classification(sc["probs_sky"], te_lincc["label"], ddf=te_lincc["ddf"], jsd=sc["jsd"])
            ablation_results[ab_name] = {
                "plasticc_wll": s_pl["plasticc_weighted_logloss"],
                "plasticc_acc": s_pl["accuracy"],
                "plasticc_macro_f1": s_pl["macro_f1"],
                "sky_acc": s_sky["accuracy"],
                "sky_macro_f1": s_sky["macro_f1"],
                "sky_galactic_f1": s_sky["galactic_macro_f1"],
                "sky_extragalactic_f1": s_sky["extragalactic_macro_f1"],
                "sky_ece": s_sky["ece"],
            }
            print(
                f"[Diag Ablation {ab_name}] PL WLL={s_pl['plasticc_weighted_logloss']:.4f} | "
                f"Sky Acc={s_sky['accuracy']:.4f} MacroF1={s_sky['macro_f1']:.4f} "
                f"(Gal {s_sky['galactic_macro_f1']:.4f} / ExGal {s_sky['extragalactic_macro_f1']:.4f})",
                flush=True,
            )
        del te, te_lincc
        gc.collect()

    # ------------------------------------------------------------------
    # 3. Zero-Shot External Transfer #1: ELAsTiCC v2 (6-band ugrizy SNANA)
    # ------------------------------------------------------------------
    ext_dir = Path("/vol/lsst_plasticc/external_cache")
    el_classes = [
        ("eb", "EB", "raw/eb_head.parquet", "raw/eb_photometry.parquet", False),
        ("rrl", "RRL", "raw/rrl_head.parquet", "raw/rrl_photometry.parquet", False),
        ("cepheid", "Cepheid_OOD", "raw/cepheid_head.parquet", "raw/cepheid_photometry.parquet", True),
        ("d_sct", "DeltaScuti_OOD", "raw/d-sct_head.parquet", "raw/d-sct_photometry.parquet", True),
    ]
    el_results: Dict[str, Any] = {"by_class": {}, "ood_vs_in_tax": {}}
    el_id_maha, el_id_jsd = [], []
    el_ood_scores: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}
    rng = np.random.default_rng(42)

    for key, label_name, h_rel, p_rel, is_ood in el_classes:
        t0 = time.perf_counter()
        hp = _download_cached(f"{ELASTICC2_BASE}{h_rel}", ext_dir / "elasticc2" / Path(h_rel).name)
        pp = _download_cached(f"{ELASTICC2_BASE}{p_rel}", ext_dir / "elasticc2" / Path(p_rel).name)
        hdf = pq.read_table(str(hp), columns=["SNID", "RA", "DEC", "MWEBV"]).to_pandas()
        hdf["SNID"] = hdf["SNID"].astype(str)
        if len(hdf) > max_per_ext_class:
            sel_idx = rng.choice(len(hdf), size=max_per_ext_class, replace=False)
            hdf = hdf.iloc[np.sort(sel_idx)].reset_index(drop=True)
        sel_snids = set(hdf["SNID"].tolist())
        meta_map = hdf.set_index("SNID").to_dict(orient="index")

        pdf = pq.read_table(str(pp), columns=["SNID", "MJD", "BAND", "FLUXCAL", "FLUXCALERR", "PHOTFLAG"]).to_pandas()
        pdf["SNID"] = pdf["SNID"].astype(str)
        pdf = pdf[pdf["SNID"].isin(sel_snids)]
        recs = []
        for snid, grp in pdf.groupby("SNID", sort=False):
            m = meta_map[snid]
            det = (grp["PHOTFLAG"].to_numpy(dtype=np.int64) & 4096) != 0
            tok = tokenize_plasticc_object(
                mjd=grp["MJD"].to_numpy(dtype=np.float64),
                passband=grp["BAND"].to_numpy(),
                flux=grp["FLUXCAL"].to_numpy(dtype=np.float64),
                flux_err=grp["FLUXCALERR"].to_numpy(dtype=np.float64),
                detected_bool=det,
                meta_row={
                    "hostgal_photoz": 0.0,
                    "hostgal_photoz_err": 0.0,
                    "mwebv": float(m["MWEBV"]) if np.isfinite(m["MWEBV"]) else 0.0,
                    "ddf_bool": 0,
                    "ra": float(m["RA"]),
                    "decl": float(m["DEC"]),
                },
            )
            if tok["n_valid"] < 5:
                continue
            tok["label"], tok["true_target"], tok["object_id"] = 0, 0, snid
            recs.append(tok)
        del pdf, hdf
        gc.collect()

        sh = pack_lsst_records_to_shard(recs)
        sc = _score_arrays_ensemble(bundle, sh, device)
        sc_nopz = _score_arrays_ensemble(bundle, sh, device, zero_photoz=True)
        preds_sky = sc["probs_sky"].argmax(axis=1)
        preds_nopz = sc_nopz["probs_sky"].argmax(axis=1)
        pred_dist = {CLASS_NAMES_LSST[c]: round(float((preds_sky == c).mean()), 4) for c in range(len(CLASS_NAMES_LSST)) if np.any(preds_sky == c)}
        pred_dist_nopz = {CLASS_NAMES_LSST[c]: round(float((preds_nopz == c).mean()), 4) for c in range(len(CLASS_NAMES_LSST)) if np.any(preds_nopz == c)}
        el_results["by_class"][label_name] = {
            "n_stars": len(recs),
            "is_unseen_ood": is_ood,
            "top_pred_dist_sky": pred_dist,
            "top_pred_dist_no_photoz": pred_dist_nopz,
            "mahalanobis_gt95_frac": round(float((sc["maha"] > m95_thr).mean()), 4),
            "mahalanobis_gt99_frac": round(float((sc["maha"] > m99_thr).mean()), 4),
            "mean_maha_norm": round(float(sc["maha"].mean()), 4),
            "mean_epistemic_jsd": round(float(sc["jsd"].mean()), 5),
        }
        if is_ood:
            el_ood_scores[label_name] = (sc["maha"], sc["jsd"])
        else:
            el_id_maha.append(sc["maha"])
            el_id_jsd.append(sc["jsd"])
        print(
            f"[Diag ELAsTiCC2 {label_name:14s}] n={len(recs)} | top={max(pred_dist.items(), key=lambda kv: kv[1])} | "
            f"Maha>95={el_results['by_class'][label_name]['mahalanobis_gt95_frac']:.3f} | "
            f"JSD={sc['jsd'].mean():.4f} ({time.perf_counter()-t0:.1f}s)",
            flush=True,
        )

    id_m = np.concatenate(el_id_maha, axis=0)
    id_j = np.concatenate(el_id_jsd, axis=0)
    m_mu, m_sd = float(id_m.mean()), float(id_m.std())
    j_mu, j_sd = float(id_j.mean()), float(id_j.std())
    id_zm = (id_m - m_mu) / m_sd if m_sd > 1e-12 else np.zeros_like(id_m)
    id_zj = (id_j - j_mu) / j_sd if j_sd > 1e-12 else np.zeros_like(id_j)
    for ood_name, (om, oj) in el_ood_scores.items():
        y_bin = np.concatenate([np.zeros(id_m.size, dtype=np.int64), np.ones(om.size, dtype=np.int64)])
        roc_m, pr_m = binary_roc_pr_auc(np.concatenate([id_m, om]), y_bin)
        roc_j, pr_j = binary_roc_pr_auc(np.concatenate([id_j, oj]), y_bin)
        o_zm = (om - m_mu) / m_sd if m_sd > 1e-12 else np.zeros_like(om)
        o_zj = (oj - j_mu) / j_sd if j_sd > 1e-12 else np.zeros_like(oj)
        comb = np.concatenate([id_zm + id_zj, o_zm + o_zj])
        roc_c, pr_c = binary_roc_pr_auc(comb, y_bin)
        el_results["ood_vs_in_tax"][ood_name] = {
            "maha_roc_auc": round(roc_m, 4),
            "maha_pr_auc": round(pr_m, 4),
            "jsd_roc_auc": round(roc_j, 4),
            "jsd_pr_auc": round(pr_j, 4),
            "combined_roc_auc": round(roc_c, 4),
            "combined_pr_auc": round(pr_c, 4),
        }

    # ------------------------------------------------------------------
    # 4. Zero-Shot External Transfer #2: Zenodo-ML Galactic Microlensing (rubin-sim)
    # ------------------------------------------------------------------
    t0 = time.perf_counter()
    zp = _download_cached(ZENODO_LSST_ML_URL, ext_dir / "zenodo_lsst_ml" / "processed.parquet")
    zdf = pq.read_table(str(zp), columns=["class", "gen_ra", "gen_dec", "gen_baseline", "timestamps", "mag", "magerr"]).to_pandas()
    zen_results: Dict[str, Any] = {"by_class": {}, "ood_vs_single_ml": {}}
    z_ml_scores: Optional[Tuple[np.ndarray, np.ndarray]] = None
    z_ood_scores: Dict[str, Tuple[np.ndarray, np.ndarray]] = {}

    for cls_name, grp in zdf.groupby("class", sort=True):
        if len(grp) > max_per_ext_class:
            sel = rng.choice(len(grp), size=max_per_ext_class, replace=False)
            grp = grp.iloc[np.sort(sel)]
        recs = []
        for idx_r, row in enumerate(grp.itertuples(index=False)):
            ra_v = float(row.gen_ra) if (pd.notna(row.gen_ra) and np.isfinite(float(row.gen_ra))) else None
            dec_v = float(row.gen_dec) if (pd.notna(row.gen_dec) and np.isfinite(float(row.gen_dec))) else None
            base_v = float(row.gen_baseline) if (pd.notna(row.gen_baseline) and np.isfinite(float(row.gen_baseline))) else None
            tok = tokenize_zenodo_lsst_microlensing_row(
                timestamps=np.asarray(row.timestamps, dtype=np.float64),
                mag=np.asarray(row.mag, dtype=np.float64),
                magerr=np.asarray(row.magerr, dtype=np.float64),
                ra_deg=ra_v,
                dec_deg=dec_v,
                baseline_mag=base_v,
                band_name="r",
            )
            if tok["n_valid"] < 5:
                continue
            tok["label"], tok["true_target"], tok["object_id"] = 0, 0, f"{cls_name}_{idx_r}"
            recs.append(tok)
        if not recs:
            continue
        sh = pack_lsst_records_to_shard(recs)
        sc = _score_arrays_ensemble(bundle, sh, device)
        preds_pl = sc["probs_pl"].argmax(axis=1)
        preds_sky = sc["probs_sky"].argmax(axis=1)
        dist_pl = {CLASS_NAMES_LSST[c]: round(float((preds_pl == c).mean()), 4) for c in range(len(CLASS_NAMES_LSST)) if np.any(preds_pl == c)}
        dist_sky = {CLASS_NAMES_LSST[c]: round(float((preds_sky == c).mean()), 4) for c in range(len(CLASS_NAMES_LSST)) if np.any(preds_sky == c)}
        zen_results["by_class"][str(cls_name)] = {
            "n_curves": len(recs),
            "top_pred_dist_plasticc": dist_pl,
            "top_pred_dist_sky": dist_sky,
            "mean_p_muLens_plasticc": round(float(sc["probs_pl"][:, 0].mean()), 4),
            "mean_p_RRL_sky": round(float(sc["probs_sky"][:, 4].mean()), 4),
            "mahalanobis_gt95_frac": round(float((sc["maha"] > m95_thr).mean()), 4),
            "mahalanobis_gt99_frac": round(float((sc["maha"] > m99_thr).mean()), 4),
            "mean_maha_norm": round(float(sc["maha"].mean()), 4),
            "mean_epistemic_jsd": round(float(sc["jsd"].mean()), 5),
        }
        if str(cls_name) == "MicroLIA_ML":
            z_ml_scores = (sc["maha"], sc["jsd"])
        elif str(cls_name) in ("Binary_ML", "Boson_Stars", "NFW"):
            z_ood_scores[str(cls_name)] = (sc["maha"], sc["jsd"])
        print(
            f"[Diag Zenodo-ML {str(cls_name):16s}] n={len(recs)} | sky_top={max(dist_sky.items(), key=lambda kv: kv[1])} | "
            f"pl_top={max(dist_pl.items(), key=lambda kv: kv[1])} | Maha>95={zen_results['by_class'][str(cls_name)]['mahalanobis_gt95_frac']:.3f} | "
            f"JSD={sc['jsd'].mean():.4f}",
            flush=True,
        )

    if z_ml_scores is not None:
        zm, zj = z_ml_scores
        zm_mu, zm_sd = float(zm.mean()), float(zm.std())
        zj_mu, zj_sd = float(zj.mean()), float(zj.std())
        z_im = (zm - zm_mu) / zm_sd if zm_sd > 1e-12 else np.zeros_like(zm)
        z_ij = (zj - zj_mu) / zj_sd if zj_sd > 1e-12 else np.zeros_like(zj)
        for ood_name, (om, oj) in z_ood_scores.items():
            y_bin = np.concatenate([np.zeros(zm.size, dtype=np.int64), np.ones(om.size, dtype=np.int64)])
            rm, pm = binary_roc_pr_auc(np.concatenate([zm, om]), y_bin)
            rj, pj = binary_roc_pr_auc(np.concatenate([zj, oj]), y_bin)
            o_zm = (om - zm_mu) / zm_sd if zm_sd > 1e-12 else np.zeros_like(om)
            o_zj = (oj - zj_mu) / zj_sd if zj_sd > 1e-12 else np.zeros_like(oj)
            zc = np.concatenate([z_im + z_ij, o_zm + o_zj])
            rc, pc = binary_roc_pr_auc(zc, y_bin)
            zen_results["ood_vs_single_ml"][ood_name] = {
                "maha_roc_auc": round(rm, 4),
                "maha_pr_auc": round(pm, 4),
                "jsd_roc_auc": round(rj, 4),
                "jsd_pr_auc": round(pj, 4),
                "combined_roc_auc": round(rc, 4),
                "combined_pr_auc": round(pc, 4),
            }

    out = {
        "checkpoints": [Path(p).name for p in ckpt_paths],
        "cal_json_path": cal_json_path,
        "early_alert_horizons": horizon_results,
        "metadata_ablations": ablation_results,
        "zero_shot_elasticc2": el_results,
        "zero_shot_zenodo_ml": zen_results,
    }
    cal_stem = Path(cal_json_path).stem.removesuffix("_cal")
    out_vol = Path("/vol/checkpoints/lsst_ens_cal") / f"{cal_stem}_diagnostics.json"
    if only_external and out_vol.is_file():
        prev = json.loads(out_vol.read_text())
        out["early_alert_horizons"] = prev.get("early_alert_horizons", {})
        out["metadata_ablations"] = prev.get("metadata_ablations", {})
    out_vol.parent.mkdir(parents=True, exist_ok=True)
    out_vol.write_text(json.dumps(out, indent=2))
    vol.commit()
    print(f"[Diag ALL DONE] saved -> {out_vol}", flush=True)
    return out


@app.local_entrypoint()
def main(
    ckpts: str = "/vol/checkpoints/lsst_v1_s1/binml_lsst_v1_s1.pt,/vol/checkpoints/lsst_v1_s2/binml_lsst_v1_s2.pt,/vol/checkpoints/lsst_v1_s3/binml_lsst_v1_s3.pt",
    cal_json: str = "/vol/checkpoints/lsst_ens_cal/binml_lsst_v1_s1_binml_lsst_v1_s2_binml_lsst_v1_s3_cal.json",
    out_file: str = "results/lsst_v1/lsst_ens3_diagnostics.json",
    max_per_ext_class: int = 5000,
):
    ckpt_list = [c.strip() for c in ckpts.split(",") if c.strip()]
    res = run_lsst_diagnostics_on_vol.remote(ckpt_list, cal_json, max_per_ext_class=max_per_ext_class)
    dest = Path(out_file)
    dest.parent.mkdir(parents=True, exist_ok=True)
    dest.write_text(json.dumps(res, indent=2))
    print(f"Saved LSST 3-seed diagnostics -> {dest}")
